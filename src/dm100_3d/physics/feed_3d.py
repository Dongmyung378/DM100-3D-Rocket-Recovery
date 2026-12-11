"""Propellant feed buffer, closed helium pressurization, and 3D cold stage separation.

Directly inherits DM100 2D's conserved 1,500 kg liquid buffer + 75 kg closed helium
inventory (`vehicle_systems.py`) and extends cold separation to full 6DOF momentum conservation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, cos, exp, hypot, isfinite, pi, radians, sin, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import EARTH_MU_M3_S2, EARTH_RADIUS_M, G0, DualTankGeometry
from dm100_3d.coords import quat_to_rotmat
from dm100_3d.physics.earth_wgs84 import wgs84_normal_gravity, wgs84_radii_of_curvature


@dataclass(frozen=True, slots=True)
class FeedSettings:
    main_tank_volume_m3: float = 15.0 * pi * 1.55**2
    liquid_density_kg_m3: float = 830.0
    buffer_capacity_kg: float = 1_500.0
    maximum_flow_kg_s: float = 650.0
    buffer_fill_time_s: float = 0.5
    flow_emptying_time_s: float = 0.05
    acquisition_time_s: float = 0.35
    acquisition_loss_time_s: float = 8.0
    settled_acceleration_m_s2: float = 0.3
    regulated_pressure_pa: float = 350_000.0
    minimum_pressure_pa: float = 220_000.0
    bottle_volume_m3: float = 1.5
    helium_total_mass_kg: float = 75.0
    gas_temperature_k: float = 290.0
    helium_specific_gas_constant_j_kg_k: float = 2_077.1
    regulator_time_s: float = 0.1
    regulator_maximum_flow_kg_s: float = 0.6
    regulator_head_pa: float = 50_000.0

    @classmethod
    def dual_tank_v2(cls, geom: DualTankGeometry | None = None) -> FeedSettings:
        """Combined dual-tank (CH4 39 m^3 + LOX 52 m^3 = 91 m^3, +9% ullage) feed settings."""
        dtg = geom or DualTankGeometry()
        return cls(
            main_tank_volume_m3=dtg.total_tank_volume_m3,
            liquid_density_kg_m3=dtg.bulk_propellant_density_kg_m3,
        )


@dataclass(frozen=True, slots=True)
class FeedState:
    buffer_kg: float
    acquisition: float
    tank_gas_kg: float
    bottle_gas_kg: float


@dataclass(frozen=True, slots=True)
class FeedRates:
    delivered_flow_kg_s: float
    pickup_flow_kg_s: float
    buffer_derivative_kg_s: float
    acquisition_derivative_s_inv: float
    tank_gas_derivative_kg_s: float
    bottle_gas_derivative_kg_s: float
    tank_pressure_pa: float
    bottle_pressure_pa: float
    demand_shortfall_kg_s: float
    inventory_valid: bool


@dataclass(frozen=True, slots=True)
class IgnitionSettings:
    delay_s: float = 0.2
    minimum_buffer_kg: float = 350.0
    minimum_pressure_pa: float = 280_000.0


@dataclass(frozen=True, slots=True)
class Separation3DSettings:
    relative_axial_speed_m_s: float = 0.5
    application_station_m: float = 20.0
    lateral_offset_x_m: float = 0.002
    lateral_offset_y_m: float = 0.0
    impulse_misalignment_deg: float = 0.0
    effective_duration_s: float = 0.15


def initial_feed_state(
    main_propellant_kg: float,
    settings: FeedSettings = FeedSettings(),
) -> FeedState:
    ullage = settings.main_tank_volume_m3 - main_propellant_kg / settings.liquid_density_kg_m3
    if ullage <= 0.0:
        raise ValueError("Main tank requires positive ullage volume")
    gas_rt = settings.helium_specific_gas_constant_j_kg_k * settings.gas_temperature_k
    tank_gas = settings.regulated_pressure_pa * ullage / gas_rt
    bottle_gas = settings.helium_total_mass_kg - tank_gas
    if bottle_gas <= 0.0:
        raise ValueError("Insufficient helium inventory for initial ullage pressure")
    return FeedState(
        buffer_kg=min(main_propellant_kg, settings.buffer_capacity_kg),
        acquisition=1.0,
        tank_gas_kg=tank_gas,
        bottle_gas_kg=bottle_gas,
    )


def feed_rates(
    main_propellant_kg: float,
    demanded_flow_kg_s: float,
    axial_proper_acceleration_m_s2: float,
    state: FeedState,
    settings: FeedSettings = FeedSettings(),
    *,
    gas_temperature_k_override: float | None = None,
) -> FeedRates:
    """Continuous feed & closed helium pressurization rates (exact DM100 2D parity)."""
    eff_gas_temp_k = (
        float(gas_temperature_k_override)
        if gas_temperature_k_override is not None
        else float(settings.gas_temperature_k)
    )
    cpp = get_cpp_backend()
    if cpp is not None:
        r = cpp.feed_rates(
            float(main_propellant_kg),
            float(demanded_flow_kg_s),
            float(axial_proper_acceleration_m_s2),
            float(state.buffer_kg),
            float(state.acquisition),
            float(state.tank_gas_kg),
            float(state.bottle_gas_kg),
            float(settings.main_tank_volume_m3),
            float(settings.liquid_density_kg_m3),
            float(settings.buffer_capacity_kg),
            float(settings.maximum_flow_kg_s),
            float(settings.buffer_fill_time_s),
            float(settings.flow_emptying_time_s),
            float(settings.acquisition_time_s),
            float(settings.acquisition_loss_time_s),
            float(settings.settled_acceleration_m_s2),
            float(settings.regulated_pressure_pa),
            float(settings.minimum_pressure_pa),
            float(settings.bottle_volume_m3),
            float(settings.helium_total_mass_kg),
            eff_gas_temp_k,
            float(settings.helium_specific_gas_constant_j_kg_k),
            float(settings.regulator_time_s),
            float(settings.regulator_maximum_flow_kg_s),
            float(settings.regulator_head_pa),
        )
        return FeedRates(
            delivered_flow_kg_s=float(r[0]),
            pickup_flow_kg_s=float(r[1]),
            buffer_derivative_kg_s=float(r[2]),
            acquisition_derivative_s_inv=float(r[3]),
            tank_gas_derivative_kg_s=float(r[4]),
            bottle_gas_derivative_kg_s=float(r[5]),
            tank_pressure_pa=float(r[6]),
            bottle_pressure_pa=float(r[7]),
            demand_shortfall_kg_s=float(r[8]),
            inventory_valid=bool(r[9]),
        )
    main = max(0.0, main_propellant_kg)
    buf = min(main, max(0.0, state.buffer_kg))
    acq = min(1.0, max(0.0, state.acquisition))
    ullage = max(1e-9, settings.main_tank_volume_m3 - main / settings.liquid_density_kg_m3)
    gas_rt = settings.helium_specific_gas_constant_j_kg_k * eff_gas_temp_k
    tank_p = max(0.0, state.tank_gas_kg) * gas_rt / ullage
    bottle_p = max(0.0, state.bottle_gas_kg) * gas_rt / settings.bottle_volume_m3

    p_margin = min(
        1.0,
        max(
            0.0,
            (tank_p - settings.minimum_pressure_pa)
            / (settings.regulated_pressure_pa - settings.minimum_pressure_pa),
        ),
    )
    p_flow_lim = settings.maximum_flow_kg_s * sqrt(p_margin)
    demand = max(0.0, demanded_flow_kg_s)
    desired_pickup = (
        demand + max(0.0, settings.buffer_capacity_kg - buf) / settings.buffer_fill_time_s
    )
    pickup = min(
        acq * p_flow_lim,
        desired_pickup,
        max(0.0, main - buf) / settings.flow_emptying_time_s,
    )
    delivered = min(demand, p_flow_lim, pickup + buf / settings.flow_emptying_time_s)
    settled = min(
        1.0, max(0.0, axial_proper_acceleration_m_s2 / settings.settled_acceleration_m_s2)
    )
    acq_tau = settings.acquisition_time_s if settled > acq else settings.acquisition_loss_time_s

    target_gas = settings.regulated_pressure_pa * ullage / gas_rt
    gas_ff = settings.regulated_pressure_pa * delivered / (settings.liquid_density_kg_m3 * gas_rt)
    req_gas = max(0.0, (target_gas - state.tank_gas_kg) / settings.regulator_time_s + gas_ff)
    reg_frac = min(1.0, max(0.0, (bottle_p - tank_p) / settings.regulator_head_pa))
    xfer = min(
        req_gas,
        reg_frac * settings.regulator_maximum_flow_kg_s,
        max(0.0, state.bottle_gas_kg) / settings.regulator_time_s,
    )
    valid = (
        isfinite(main_propellant_kg)
        and main_propellant_kg >= -1e-6
        and -1e-6 <= state.buffer_kg <= min(main, settings.buffer_capacity_kg) + 1e-6
        and -1e-8 <= state.acquisition <= 1.0 + 1e-8
        and state.tank_gas_kg >= -1e-8
        and state.bottle_gas_kg >= -1e-8
        and abs(state.tank_gas_kg + state.bottle_gas_kg - settings.helium_total_mass_kg) <= 1e-6
    )
    return FeedRates(
        delivered_flow_kg_s=delivered,
        pickup_flow_kg_s=pickup,
        buffer_derivative_kg_s=pickup - delivered,
        acquisition_derivative_s_inv=(settled - acq) / acq_tau,
        tank_gas_derivative_kg_s=xfer,
        bottle_gas_derivative_kg_s=-xfer,
        tank_pressure_pa=tank_p,
        bottle_pressure_pa=bottle_p,
        demand_shortfall_kg_s=demand - delivered,
        inventory_valid=bool(valid),
    )


def step_propellant_utilization(
    m_lox_kg: float,
    m_ch4_kg: float,
    delivered_flow_kg_s: float,
    tank_pressure_pa: float,
    axial_accel_m_s2: float,
    dt_s: float,
    of_nom: float,
    lox_density_kg_m3: float,
    ch4_density_kg_m3: float,
    tank_inner_radius_m: float,
    dome_depth_m: float,
) -> tuple[float, float, float, float, float, bool]:
    """L1.2 independent LOX/CH4 PU & head-driven O/F shift (exact mirror of C++20)."""
    m_l = max(0.0, float(m_lox_kg))
    m_c = max(0.0, float(m_ch4_kg))
    area = pi * tank_inner_radius_m * tank_inner_radius_m
    v_dome = (2.0 / 3.0) * area * max(0.0, dome_depth_m)

    def _fill_h(m_kg: float, rho: float) -> float:
        v = m_kg / max(1.0, rho)
        if dome_depth_m <= 1e-9:
            return v / area
        if v <= v_dome:
            w = max(0.0, min(1.0, v / v_dome))
            eta = max(
                0.0,
                min(1.0, 1.0 + 2.0 * cos((2.0 * pi - acos(max(-1.0, min(1.0, 1.0 - w)))) / 3.0)),
            )
            return eta * dome_depth_m
        return dome_depth_m + (v - v_dome) / area

    h_l = _fill_h(m_l, lox_density_kg_m3)
    h_c = _fill_h(m_c, ch4_density_kg_m3)
    a_ax = max(0.0, float(axial_accel_m_s2))
    p_ull = max(100_000.0, float(tank_pressure_pa))
    f_l_nom = of_nom / (1.0 + of_nom)
    mdot_l_nom = max(0.0, float(delivered_flow_kg_s)) * f_l_nom
    mdot_c_nom = max(0.0, float(delivered_flow_kg_s)) - mdot_l_nom
    p_in_l = p_ull + lox_density_kg_m3 * a_ax * h_l - 0.12 * mdot_l_nom * mdot_l_nom
    p_in_c = p_ull + ch4_density_kg_m3 * a_ax * h_c - 0.95 * mdot_c_nom * mdot_c_nom
    p_in_l_ref = 350_000.0 + 1_141.0 * 9.80665 * 6.7 - 0.12 * 370.0 * 370.0
    p_in_c_ref = 350_000.0 + 422.0 * 9.80665 * 5.0 - 0.95 * 103.0 * 103.0
    head_ratio = sqrt((max(p_in_l, 80_000.0) / p_in_l_ref) / (max(p_in_c, 80_000.0) / p_in_c_ref))
    of_open = max(3.20, min(4.00, of_nom * head_ratio))
    pu_trim = 1.0
    if m_l > 5.0 and m_c > 2.0:
        ratio_err = (m_l / m_c) / of_nom - 1.0
        pu_trim = max(0.96, min(1.04, 1.0 + 1.8 * ratio_err))
    of_act = max(3.15, min(4.05, of_open * pu_trim))
    d_of = of_act - 3.55
    cstar_eff = max(0.94, min(1.0, 1.0 - 0.045 * d_of * d_of))
    dm_tot = max(0.0, float(delivered_flow_kg_s)) * max(0.0, float(dt_s))
    dm_l = dm_tot * (of_act / (1.0 + of_act))
    dm_c = dm_tot - dm_l
    dryout = (dm_tot > 1e-9) and ((dm_l > m_l + 1e-9) or (dm_c > m_c + 1e-9))
    return (max(0.0, m_l - dm_l), max(0.0, m_c - dm_c), of_act, cstar_eff, pu_trim, dryout)


def compute_npsha_3d(
    tank_pressure_pa: float,
    liquid_temp_k: float,
    liquid_mass_kg: float,
    liquid_density_kg_m3: float,
    tank_inner_radius_m: float,
    dome_depth_m: float,
    axial_accel_m_s2: float,
    line_flow_kg_s: float,
    is_lox: bool,
) -> tuple[float, float, float, bool]:
    """L1.3 hydrostatic + Antoine cryogenic vapor-pressure NPSHa (exact C++20 mirror)."""
    rho = max(100.0, float(liquid_density_kg_m3))
    t_k = max(65.0, min(145.0, float(liquid_temp_k)))
    t_nbp = 90.2 if is_lox else 111.7
    a_ant = 7.85 if is_lox else 8.10
    p_vap = 101_325.0 * exp(max(-8.0, min(3.5, a_ant * (1.0 - t_nbp / t_k))))

    area = pi * tank_inner_radius_m * tank_inner_radius_m
    v_dome = (2.0 / 3.0) * area * max(0.0, dome_depth_m)
    v_liq = max(0.0, float(liquid_mass_kg)) / rho
    if dome_depth_m <= 1e-9:
        h_liq = v_liq / max(area, 1e-6)
    elif v_liq <= v_dome:
        w = max(0.0, min(1.0, v_liq / max(v_dome, 1e-9)))
        eta = max(
            0.0,
            min(1.0, 1.0 + 2.0 * cos((2.0 * pi - acos(max(-1.0, min(1.0, 1.0 - w)))) / 3.0)),
        )
        h_liq = eta * dome_depth_m
    else:
        h_liq = dome_depth_m + (v_liq - v_dome) / max(area, 1e-6)

    a_ax = max(0.0, float(axial_accel_m_s2))
    k_line = 0.12 if is_lox else 0.95
    dp_line = k_line * float(line_flow_kg_s) * float(line_flow_kg_s)
    p_inlet = float(tank_pressure_pa) + rho * a_ax * h_liq - dp_line
    npsha_m = (p_inlet - p_vap) / (rho * G0)
    margin_m = npsha_m - 6.5
    cavitating = (float(line_flow_kg_s) > 2.0) and (margin_m < 0.0)
    return (npsha_m, p_vap, margin_m, cavitating)


def ignition_ready(
    state: FeedState,
    tank_pressure_pa: float,
    settings: IgnitionSettings = IgnitionSettings(),
) -> bool:
    return bool(
        state.buffer_kg >= settings.minimum_buffer_kg
        and tank_pressure_pa >= settings.minimum_pressure_pa
    )


def separation_event_3d(
    *,
    stack_pos_com_enu_m: ArrayLike,
    stack_vel_com_enu_m_s: ArrayLike,
    quat_wxyz: ArrayLike,
    omega_body_rad_s: ArrayLike,
    booster_mass_kg: float,
    upper_mass_kg: float,
    booster_cg_station_m: float,
    upper_cg_station_m: float,
    booster_inertia_diag_kg_m2: tuple[float, float, float],
    upper_inertia_diag_kg_m2: tuple[float, float, float],
    settings: Separation3DSettings = Separation3DSettings(),
) -> dict[str, NDArray[np.float64] | float]:
    """Momentum-conserving 6DOF cold pusher separation at the interstage interface."""
    p_stack = np.asarray(stack_pos_com_enu_m, dtype=np.float64).reshape(3)
    v_stack = np.asarray(stack_vel_com_enu_m_s, dtype=np.float64).reshape(3)
    om_b = np.asarray(omega_body_rad_s, dtype=np.float64).reshape(3)
    rot_wb = quat_to_rotmat(quat_wxyz)

    m_tot = booster_mass_kg + upper_mass_kg
    stack_cg = (booster_mass_kg * booster_cg_station_m + upper_mass_kg * upper_cg_station_m) / m_tot

    r_b_rel = np.array([0.0, 0.0, booster_cg_station_m - stack_cg], dtype=np.float64)
    r_u_rel = np.array([0.0, 0.0, upper_cg_station_m - stack_cg], dtype=np.float64)

    p_b = p_stack + rot_wb @ r_b_rel
    p_u = p_stack + rot_wb @ r_u_rel
    v_b_pre = v_stack + rot_wb @ np.cross(om_b, r_b_rel)
    v_u_pre = v_stack + rot_wb @ np.cross(om_b, r_u_rel)

    # Reduced mass & equal/opposite impulse along body +z_b (with optional tiny misalignment)
    m_red = (booster_mass_kg * upper_mass_kg) / m_tot
    j_mag = m_red * settings.relative_axial_speed_m_s
    mis = radians(settings.impulse_misalignment_deg)
    j_body_on_upper = j_mag * np.array([sin(mis), 0.0, sqrt(max(0.0, 1.0 - sin(mis) ** 2))])
    j_world_on_upper = rot_wb @ j_body_on_upper

    v_u_post = v_u_pre + j_world_on_upper / upper_mass_kg
    v_b_post = v_b_pre - j_world_on_upper / booster_mass_kg

    # Interface application point in body frame relative to each stage COM
    r_app_b = np.array(
        [
            settings.lateral_offset_x_m,
            settings.lateral_offset_y_m,
            settings.application_station_m - booster_cg_station_m,
        ],
        dtype=np.float64,
    )
    r_app_u = np.array(
        [
            settings.lateral_offset_x_m,
            settings.lateral_offset_y_m,
            settings.application_station_m - upper_cg_station_m,
        ],
        dtype=np.float64,
    )

    ib = np.asarray(booster_inertia_diag_kg_m2, dtype=np.float64)
    iu = np.asarray(upper_inertia_diag_kg_m2, dtype=np.float64)
    d_om_b = np.cross(r_app_b, -j_body_on_upper) / ib
    d_om_u = np.cross(r_app_u, j_body_on_upper) / iu
    om_b_post = om_b + d_om_b
    om_u_post = om_b + d_om_u

    # Audit linear & angular momentum conservation (L11.6)
    p_lin_pre = m_tot * v_stack
    p_lin_post = booster_mass_kg * v_b_post + upper_mass_kg * v_u_post
    lin_res = float(np.linalg.norm(p_lin_post - p_lin_pre))
    v_b_rel_pre_b = np.cross(om_b, r_b_rel)
    v_u_rel_pre_b = np.cross(om_b, r_u_rel)
    v_b_rel_post_b = v_b_rel_pre_b - j_body_on_upper / booster_mass_kg
    v_u_rel_post_b = v_u_rel_pre_b + j_body_on_upper / upper_mass_kg
    l_pre = (
        (ib + iu) * om_b
        + np.cross(r_b_rel, booster_mass_kg * v_b_rel_pre_b)
        + np.cross(r_u_rel, upper_mass_kg * v_u_rel_pre_b)
    )
    l_post = (
        ib * om_b_post
        + iu * om_u_post
        + np.cross(r_b_rel, booster_mass_kg * v_b_rel_post_b)
        + np.cross(r_u_rel, upper_mass_kg * v_u_rel_post_b)
    )
    ang_res = float(np.linalg.norm(l_post - l_pre))

    return {
        "booster_pos_enu_m": p_b,
        "booster_vel_enu_m_s": v_b_post,
        "booster_omega_body_rad_s": om_b_post,
        "upper_pos_enu_m": p_u,
        "upper_vel_enu_m_s": v_u_post,
        "upper_omega_body_rad_s": om_u_post,
        "linear_momentum_residual_kg_m_s": lin_res,
        "angular_momentum_residual_nm_s": ang_res,
        "pulse_accel_rad_s2": float(np.linalg.norm(d_om_b) / settings.effective_duration_s),
    }


@dataclass(slots=True)
class Stage2PlumeState3D:
    """Mutable post-separation Stage 2 kinematic & vacuum plume impingement tracker."""

    active: bool = False
    elapsed_s: float = 0.0
    pos_enu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    prop_kg: float = 0.0
    heading_rad: float = 0.0
    has_clearance_at_ign: bool = False
    clearance_at_ignition_m: float = 0.0
    peak_force_n: float = 0.0
    last_heat_flux_w_m2: float = 0.0
    peak_heat_flux_w_m2: float = 0.0


def init_stage2_plume_state_3d(
    pos_enu_m: ArrayLike,
    vel_enu_m_s: ArrayLike,
    prop_kg: float,
) -> Stage2PlumeState3D:
    """Initialize Stage 2 post-separation tracker from exact separation state."""
    p = np.asarray(pos_enu_m, dtype=np.float64).reshape(3)
    v = np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3)
    vh = hypot(float(v[0]), float(v[1]))
    heading = atan2(float(v[1]), float(v[0])) if vh > 1e-3 else 0.0
    return Stage2PlumeState3D(
        active=True,
        elapsed_s=0.0,
        pos_enu_m=(float(p[0]), float(p[1]), float(p[2])),
        vel_enu_m_s=(float(v[0]), float(v[1]), float(v[2])),
        prop_kg=float(prop_kg),
        heading_rad=heading,
        has_clearance_at_ign=False,
        clearance_at_ignition_m=0.0,
        peak_force_n=0.0,
        last_heat_flux_w_m2=0.0,
        peak_heat_flux_w_m2=0.0,
    )


def step_stage2_plume_impingement_3d(
    state: Stage2PlumeState3D,
    *,
    dt_s: float,
    booster_pos_com_enu_m: NDArray[np.float64],
    booster_rot_wb: NDArray[np.float64],
    booster_cg_station_m: float,
    body_length_m: float,
    body_radius_m: float,
    ignition_coast_s: float,
    vacuum_thrust_n: float,
    vacuum_isp_s: float,
    dry_mass_kg: float,
    payload_mass_kg: float,
    fairing_mass_kg: float,
    fairing_jettison_alt_m: float,
    latitude_deg: float,
    use_wgs84_j2: bool,
    use_v50_peg: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Advance Stage 2 kinematics and compute Simons + Newtonian vacuum plume impingement on S1.

    Returns `(force_world_n, torque_body_nm)` exerted on Stage 1 booster at the interstage top,
    and updates `state.last_heat_flux_w_m2` / `peak_heat_flux_w_m2` (convective + CO2/H2O rad).
    Exact IEEE-754 float64 mirror of `plant_physics_v2.hpp:step_stage2_plume_impingement_3d_cpp`.
    """
    state.last_heat_flux_w_m2 = 0.0
    if (not state.active) or state.elapsed_s > ignition_coast_s + 12.0:
        state.active = False
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    t_rel = state.elapsed_s
    lit = (t_rel >= ignition_coast_s) and (state.prop_kg > 0.0)
    burn_t = max(0.0, t_rel - ignition_coast_s)
    hx = cos(state.heading_rad)
    hy = sin(state.heading_rad)
    px, py, pz = state.pos_enu_m
    vx, vy, vz = state.vel_enu_m_s

    if use_wgs84_j2:
        h_s2 = max(pz, 0.0)
        g_loc = wgs84_normal_gravity(latitude_deg, h_s2)
        r_m, r_n = wgs84_radii_of_curvature(latitude_deg)
        a_cent = (vx * vx) / (r_n + h_s2) + (vy * vy) / (r_m + h_s2)
    else:
        r_loc = EARTH_RADIUS_M + max(pz, 0.0)
        g_loc = EARTH_MU_M3_S2 / (r_loc * r_loc)
        a_cent = (vx * vx + vy * vy) / r_loc

    m_fair = fairing_mass_kg if (fairing_mass_kg > 0.0 and pz < fairing_jettison_alt_m) else 0.0
    m_s2 = dry_mass_kg + payload_mass_kg + m_fair + state.prop_kg
    thrust_s2 = min(vacuum_thrust_n, 4.5 * G0 * m_s2) if use_v50_peg else vacuum_thrust_n

    if not lit:
        v_mag = sqrt(vx * vx + vy * vy + vz * vz)
        if v_mag > 1.0:
            ux, uy, uz = vx / v_mag, vy / v_mag, vz / v_mag
        else:
            ux, uy, uz = hx, hy, 0.0
    elif use_v50_peg:
        # Live closed-loop Powered Explicit Guidance (PEG) pitch steering (matches orbit_3d.py)
        v_t = hypot(vx, vy)
        alt_m = max(0.0, pz)
        a_thr_peg = thrust_s2 / max(m_s2, 1.0)
        v_r_tgt = max(0.0, min(420.0, (185_000.0 - alt_m) * 0.0042))
        t_hor = max(12.0, min(55.0, (7_850.0 - v_t) / max(a_thr_peg, 5.0)))
        a_r_cmd = (g_loc - a_cent) + (v_r_tgt - vz) / t_hor
        sin_p = max(-0.08, min(0.38, a_r_cmd / max(a_thr_peg, 1.0)))
        cos_p = sqrt(max(0.0, 1.0 - sin_p * sin_p))
        ux, uy, uz = cos_p * hx, cos_p * hy, sin_p
    else:
        pitch_rad = radians(max(0.0, 14.0 - 0.06 * burn_t))
        cp = cos(pitch_rad)
        sp = sin(pitch_rad)
        ux, uy, uz = cp * hx, cp * hy, sp

    fw_x = 0.0
    fw_y = 0.0
    fw_z = 0.0
    tb_x = 0.0
    tb_y = 0.0
    tb_z = 0.0

    if lit:
        # Stage 2 nozzle sits 4.0 m aft of Stage 2 CoM (28.0 - 24.0 m)
        pnx = px - 4.0 * ux
        pny = py - 4.0 * uy
        pnz = pz - 4.0 * uz
        z_top_rel = body_length_m - booster_cg_station_m
        zbx = float(booster_rot_wb[0, 2])
        zby = float(booster_rot_wb[1, 2])
        zbz = float(booster_rot_wb[2, 2])
        dx = float(booster_pos_com_enu_m[0]) + z_top_rel * zbx - pnx
        dy = float(booster_pos_com_enu_m[1]) + z_top_rel * zby - pny
        dz = float(booster_pos_com_enu_m[2]) + z_top_rel * zbz - pnz
        d = sqrt(dx * dx + dy * dy + dz * dz)
        if not state.has_clearance_at_ign:
            state.has_clearance_at_ign = True
            state.clearance_at_ignition_m = d
        d_safe = max(d, 0.5)
        udx = dx / d_safe
        udy = dy / d_safe
        udz = dz / d_safe
        # Exhaust jet points aft (-u_s2)
        cos_phi = -(udx * ux + udy * uy + udz * uz)
        if cos_phi > 0.15 and d < 120.0:
            u_r = max(0.0, min(1.0, burn_t / 0.15))
            ramp = u_r * u_r * (3.0 - 2.0 * u_r)
            c2 = cos_phi * cos_phi
            d_eff = max(d, 1.0)
            p_plume = (3.0 * thrust_s2 * ramp) / (pi * d_eff * d_eff) * (c2 * c2)
            a_top = pi * body_radius_m * body_radius_m
            u_dot_zb = udx * zbx + udy * zby + udz * zbz
            cos_inc = max(0.0, -u_dot_zb)
            if cos_inc > 1e-6:
                f_ax = p_plume * a_top * (cos_inc * cos_inc)
                f_sh = 0.25 * p_plume * a_top * cos_inc
                tx = udx - u_dot_zb * zbx
                ty = udy - u_dot_zb * zby
                tz = udz - u_dot_zb * zbz
                fw_x = -f_ax * zbx + f_sh * tx
                fw_y = -f_ax * zby + f_sh * ty
                fw_z = -f_ax * zbz + f_sh * tz
                fb_x = (
                    float(booster_rot_wb[0, 0]) * fw_x
                    + float(booster_rot_wb[1, 0]) * fw_y
                    + float(booster_rot_wb[2, 0]) * fw_z
                )
                fb_y = (
                    float(booster_rot_wb[0, 1]) * fw_x
                    + float(booster_rot_wb[1, 1]) * fw_y
                    + float(booster_rot_wb[2, 1]) * fw_z
                )
                tb_x = -z_top_rel * fb_y
                tb_y = z_top_rel * fb_x
                tb_z = 0.0
                f_mag = sqrt(fw_x * fw_x + fw_y * fw_y + fw_z * fw_z)
                if f_mag > state.peak_force_n:
                    state.peak_force_n = f_mag
                # Convective + CO2/H2O radiative plume heat flux onto Stage 1 interstage rim
                v_jet = vacuum_isp_s * G0
                q_conv_s2 = 0.085 * p_plume * v_jet * cos_inc
                q_rad_s2 = (0.06 * thrust_s2 * ramp * v_jet) / (4.0 * pi * d_eff * d_eff) * cos_inc
                q_s2 = q_conv_s2 + q_rad_s2
                state.last_heat_flux_w_m2 = q_s2
                if q_s2 > state.peak_heat_flux_w_m2:
                    state.peak_heat_flux_w_m2 = q_s2

    ax = 0.0
    ay = 0.0
    az = -g_loc + a_cent
    if lit:
        a_thr = thrust_s2 / max(m_s2, 1.0)
        ax += a_thr * ux
        ay += a_thr * uy
        az += a_thr * uz
        mdot = thrust_s2 / (vacuum_isp_s * G0)
        state.prop_kg = max(0.0, state.prop_kg - mdot * dt_s)

    half_dt2 = 0.5 * dt_s * dt_s
    state.pos_enu_m = (
        px + vx * dt_s + ax * half_dt2,
        py + vy * dt_s + ay * half_dt2,
        pz + vz * dt_s + az * half_dt2,
    )
    state.vel_enu_m_s = (vx + ax * dt_s, vy + ay * dt_s, vz + az * dt_s)
    state.elapsed_s += dt_s
    if state.elapsed_s > ignition_coast_s + 12.0:
        state.active = False

    return (fw_x, fw_y, fw_z), (tb_x, tb_y, tb_z)
