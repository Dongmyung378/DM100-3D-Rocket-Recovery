"""DM100 3D v4.0.0 Next-Gen Mission Physics & GNC Kernels (Python Golden Reference).

Matches `cpp/include/dm100/v40_nextgen.hpp` to strict IEEE-754 float64 precision:
  - Track A: Mechazilla Chopstick Tower Catch compliant twin-pin damper arms model
  - Track B: Mars 0.38g CO2 atmosphere, dust-storm wind, SRP bow-shock aero &
             complete 6DOF RK4 Mars Supersonic Retro-Propulsion (Mach 2.5 -> 0) engine
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import acos, cos, degrees, exp, hypot, log, pi, radians, sin, sqrt, tan
from typing import Any

import numpy as np

from dm100_3d.coords import (
    normalize_quat_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
    quat_to_rotmat,
    rotmat_to_quat_wxyz,
)


def _pointing_dir_to_quat_wxyz(dir_enu: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(dir_enu))
    zb = np.array([0.0, 0.0, 1.0], dtype=np.float64) if nrm < 1e-12 else (dir_enu / nrm)
    y_ref = np.array([1.0, 0.0, 0.0] if abs(float(zb[1])) > 0.98 else [0.0, 1.0, 0.0])
    yb = y_ref - float(np.dot(y_ref, zb)) * zb
    yb = yb / float(np.linalg.norm(yb))
    xb = np.cross(yb, zb)
    xb = xb / float(np.linalg.norm(xb))
    rot = np.column_stack((xb, yb, zb))
    return rotmat_to_quat_wxyz(rot)


G0 = 9.80665
MARS_G0 = 3.72076
MARS_RADIUS_M = 3_389_500.0
MARS_OMEGA_RAD_S = 7.088218e-5
MARS_GAMMA_CO2 = 1.294
MARS_GAS_R = 188.92
MARS_SUTTON_GRAVES_K = 1.898e-4


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _smoothstep(x: float) -> float:
    t = _clamp(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ============================================================================
# Track A: Mechazilla Chopstick Tower Catch (Compliant Visco-Elastic Arms)
# ============================================================================


@dataclass(frozen=True, slots=True)
class ChopstickCatchConfig3D:
    enabled: bool = False
    rail_height_m: float = 32.0
    pin_station_m: float = 23.2
    pin_half_span_m: float = 1.90
    capture_radius_m: float = 2.40
    rail_stiffness_n_m: float = 240_000.0
    rail_damping_n_s_m: float = 110_000.0
    lateral_stiffness_n_m: float = 35_000.0
    lateral_damping_n_s_m: float = 55_000.0
    angular_damping_nm_s: float = 180_000.0
    max_arm_stroke_m: float = 1.20
    max_pin_load_n: float = 380_000.0
    cutoff_load_fraction: float = 0.35
    settle_duration_s: float = 4.0


@dataclass(slots=True)
class ChopstickArmForceOut3D:
    force_world_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_body_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    arm_closure: float = 0.0
    pin_height_m: float = 0.0
    arm_stroke_m: float = 0.0
    total_vertical_load_n: float = 0.0
    max_single_pin_load_n: float = 0.0
    engaged: bool = False


class ChopstickCatchArms3D:
    """Twin-pin compliant visco-elastic Mechazilla catch arms."""

    def __init__(self, cfg: ChopstickCatchConfig3D | None = None) -> None:
        self.cfg = cfg or ChopstickCatchConfig3D()
        self.reset(self.cfg)

    def reset(self, cfg: ChopstickCatchConfig3D) -> None:
        self.cfg = cfg
        self.arm_closure = 0.0
        self.capture_armed = False
        self.first_contact_recorded = False
        self.first_contact_time_s = -1.0
        self.contact_pos_err_m = 0.0
        self.contact_vz_m_s = 0.0
        self.contact_vh_m_s = 0.0
        self.contact_tilt_deg = 0.0
        self.contact_rate_deg_s = 0.0
        self.max_arm_stroke_m = 0.0
        self.max_pin_load_n = 0.0
        self.max_contact_load_g = 0.0
        self.engage_hold_s = 0.0
        self.engine_cutoff_latched = False
        self.caught_stable = False

    def step(
        self,
        dt: float,
        time_s: float,
        pos_com_enu: np.ndarray,
        vel_com_enu: np.ndarray,
        r_wb: np.ndarray,
        omega_body_rad_s: np.ndarray,
        cg_m: float,
        mass_kg: float,
        descending_terminal: bool,
    ) -> ChopstickArmForceOut3D:
        out = ChopstickArmForceOut3D()
        if not self.cfg.enabled:
            return out
        dz_pin_b = self.cfg.pin_station_m - cg_m
        p_pin_c = pos_com_enu + r_wb @ np.array([0.0, 0.0, dz_pin_b], dtype=np.float64)
        out.pin_height_m = float(p_pin_c[2])
        r_xy_pin = hypot(float(p_pin_c[0]), float(p_pin_c[1]))

        if (
            descending_terminal
            and float(p_pin_c[2]) < self.cfg.rail_height_m + 45.0
            and float(vel_com_enu[2]) < 4.0
        ):
            self.capture_armed = True
        target_closure = (
            _smoothstep((self.cfg.rail_height_m + 20.0 - float(p_pin_c[2])) / 16.0)
            if (
                self.capture_armed
                and float(p_pin_c[2]) < self.cfg.rail_height_m + 24.0
                and r_xy_pin < self.cfg.capture_radius_m + 3.0
            )
            else 0.0
        )
        max_d = 0.85 * dt
        self.arm_closure = _clamp(
            self.arm_closure + _clamp(target_closure - self.arm_closure, -max_d, max_d),
            0.0,
            1.0,
        )
        out.arm_closure = self.arm_closure

        if (
            (not self.capture_armed)
            or self.arm_closure < 0.55
            or r_xy_pin > self.cfg.capture_radius_m
        ):
            return out

        pin_offsets = (
            np.array([0.0, self.cfg.pin_half_span_m, dz_pin_b], dtype=np.float64),
            np.array([0.0, -self.cfg.pin_half_span_m, dz_pin_b], dtype=np.float64),
        )
        f_tot_w = np.zeros(3, dtype=np.float64)
        tau_tot_b = np.zeros(3, dtype=np.float64)
        max_stroke_step = 0.0
        max_pin_f_step = 0.0
        fz_sum = 0.0
        any_contact = False

        for r_b in pin_offsets:
            r_w = r_wb @ r_b
            p_w = pos_com_enu + r_w
            v_b = np.cross(omega_body_rad_s, r_b)
            v_w = vel_com_enu + r_wb @ v_b

            pen = self.cfg.rail_height_m - float(p_w[2])
            if pen > 0.0:
                any_contact = True
                if pen > max_stroke_step:
                    max_stroke_step = pen
                kz = 0.5 * self.cfg.rail_stiffness_n_m
                cz = 0.5 * self.cfg.rail_damping_n_s_m
                fz = max(0.0, kz * pen - cz * float(v_w[2]))
                eng_w = _smoothstep(pen / 0.04)
                kxy = 0.5 * self.cfg.lateral_stiffness_n_m * eng_w
                cxy = 0.5 * self.cfg.lateral_damping_n_s_m * eng_w
                fx = -kxy * _clamp(float(p_w[0]), -0.45, 0.45) - cxy * float(v_w[0])
                fy = -kxy * _clamp(float(p_w[1]), -0.45, 0.45) - cxy * float(v_w[1])
                f_pin_w = np.array([fx, fy, fz], dtype=np.float64)
                pin_mag = float(np.linalg.norm(f_pin_w))
                if pin_mag > max_pin_f_step:
                    max_pin_f_step = pin_mag
                fz_sum += fz

                f_tot_w += f_pin_w
                f_pin_b = r_wb.T @ f_pin_w
                tau_tot_b += np.cross(r_b, f_pin_b)

        if any_contact:
            load_frac = _clamp(fz_sum / max(mass_kg * G0, 1.0), 0.0, 1.2)
            c_rot = self.cfg.angular_damping_nm_s * _smoothstep(load_frac / 0.25)
            tau_tot_b[0] -= c_rot * float(omega_body_rad_s[0])
            tau_tot_b[1] -= c_rot * float(omega_body_rad_s[1])
            tau_tot_b[2] -= 0.35 * c_rot * float(omega_body_rad_s[2])

            out.engaged = True
            out.force_world_n = (float(f_tot_w[0]), float(f_tot_w[1]), float(f_tot_w[2]))
            out.torque_body_nm = (float(tau_tot_b[0]), float(tau_tot_b[1]), float(tau_tot_b[2]))
            out.arm_stroke_m = max_stroke_step
            out.total_vertical_load_n = fz_sum
            out.max_single_pin_load_n = max_pin_f_step

            self.max_arm_stroke_m = max(self.max_arm_stroke_m, max_stroke_step)
            self.max_pin_load_n = max(self.max_pin_load_n, max_pin_f_step)
            load_g = float(np.linalg.norm(f_tot_w)) / max(mass_kg * G0, 1.0)
            self.max_contact_load_g = max(self.max_contact_load_g, load_g)

            if not self.first_contact_recorded:
                self.first_contact_recorded = True
                self.first_contact_time_s = time_s
                self.contact_pos_err_m = r_xy_pin
                self.contact_vz_m_s = max(0.0, -float(vel_com_enu[2]))
                self.contact_vh_m_s = hypot(float(vel_com_enu[0]), float(vel_com_enu[1]))
                self.contact_tilt_deg = degrees(acos(_clamp(float(r_wb[2, 2]), -1.0, 1.0)))
                self.contact_rate_deg_s = degrees(float(np.linalg.norm(omega_body_rad_s)))

            if fz_sum >= self.cfg.cutoff_load_fraction * mass_kg * G0:
                self.engine_cutoff_latched = True
            if self.engine_cutoff_latched:
                self.engage_hold_s += dt
                spd = float(np.linalg.norm(vel_com_enu))
                om_deg = degrees(float(np.linalg.norm(omega_body_rad_s)))
                tilt_deg = degrees(acos(_clamp(float(r_wb[2, 2]), -1.0, 1.0)))
                if (
                    self.engage_hold_s >= self.cfg.settle_duration_s
                    and spd <= 0.15
                    and om_deg <= 0.8
                    and tilt_deg <= 4.0
                ):
                    self.caught_stable = True
        return out


# ============================================================================
# Track B: Mars 0.38g CO2 Atmosphere, Dust Storm & Supersonic Retro-Propulsion
# ============================================================================


def mars_atmosphere_at(
    altitude_m: float, density_scale: float = 1.0
) -> tuple[float, float, float, float]:
    """Return (density_kg_m3, pressure_pa, temperature_k, speed_of_sound_m_s)."""
    h = max(0.0, float(altitude_m))
    temp_k = max(145.0, 215.0 - 0.0018 * h)
    rho = max(1e-12, float(density_scale) * 0.0155 * exp(-h / 10_800.0))
    p_pa = rho * MARS_GAS_R * temp_k
    a_ms = sqrt(MARS_GAMMA_CO2 * MARS_GAS_R * temp_k)
    return rho, p_pa, temp_k, a_ms


def mars_gravity_at(altitude_m: float) -> float:
    r_ratio = MARS_RADIUS_M / (MARS_RADIUS_M + max(0.0, float(altitude_m)))
    return MARS_G0 * r_ratio * r_ratio


def mars_srp_drag_multiplier(mach: float, thrust_coeff: float) -> float:
    m_w = _smoothstep((mach - 0.80) / 0.85)
    ct_w = _clamp(thrust_coeff / 1.50, 0.0, 1.0)
    return 1.0 - 0.65 * m_w * ct_w


@dataclass(frozen=True, slots=True)
class MarsSrpScenario3D:
    name: str = "mars-srp-nominal"
    seed: int = 4001
    init_pos_enu_m: tuple[float, float, float] = (-12_500.0, 450.0, 15_500.0)
    init_vel_enu_m_s: tuple[float, float, float] = (495.0, -22.0, -235.0)
    init_propellant_kg: float = 14_000.0
    dry_mass_kg: float = 8_550.0
    density_scale: float = 1.0
    dust_opacity_tau: float = 0.8
    wind_x_m_s: float = 12.0
    wind_y_m_s: float = -8.0
    gust_amp_m_s: float = 4.0
    regolith_slope_deg: float = 1.2
    latitude_deg: float = 18.4
    thrust_scale: float = 1.0
    sensor_noise_scale: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class _SplitMix64Mars:
    def __init__(self, seed: int) -> None:
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_uniform(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def next_normal(self) -> float:
        u1 = max(1e-12, self.next_uniform())
        u2 = self.next_uniform()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * pi * u2)


def _mars_wind_at(alt_m: float, time_s: float, sc: MarsSrpScenario3D) -> np.ndarray:
    h_w = _smoothstep(alt_m / 9_000.0)
    dust_f = 1.0 + 0.35 * _clamp((sc.dust_opacity_tau - 0.5) / 2.5, 0.0, 1.0)
    gust = (
        sc.gust_amp_m_s
        * dust_f
        * sin(0.28 * time_s + 0.0004 * alt_m)
        * (0.35 + 0.65 * exp(-alt_m / 4_500.0))
    )
    wx = (0.35 + 0.65 * h_w) * sc.wind_x_m_s * dust_f + gust
    wy = (0.35 + 0.65 * h_w) * sc.wind_y_m_s * dust_f + 0.6 * gust * cos(0.19 * time_s)
    return np.array([wx, wy, 0.0], dtype=np.float64)


def run_mars_srp_episode_py(
    sc: MarsSrpScenario3D, *, record_trace: bool = False
) -> tuple[dict[str, Any], list[list[float]]]:
    """Pure Python Golden Reference for Mars 0.38g SRP EDL (matches C++20 to < 1e-11)."""
    isp_mars = 352.0
    single_max_thrust_n = 220_000.0
    single_min_thrust_n = 20_000.0
    ref_area_m2 = 7.55
    body_len_m = 24.0
    body_rad_m = 1.55
    foot_offset_m = 9.5
    dt = 0.01
    max_steps = int(190.0 / dt)

    pos = np.array(sc.init_pos_enu_m, dtype=np.float64)
    vel = np.array(sc.init_vel_enu_m_s, dtype=np.float64)
    prop_kg = float(sc.init_propellant_kg)

    v0_air = vel - _mars_wind_at(float(pos[2]), 0.0, sc)
    retro0 = -v0_air / max(float(np.linalg.norm(v0_air)), 1e-6)
    quat = _pointing_dir_to_quat_wxyz(retro0)
    omega = np.zeros(3, dtype=np.float64)

    rng = _SplitMix64Mars(sc.seed ^ 0x4D415253535250)

    tps_temp_k = 215.0
    peak_tps_temp_k = 215.0
    peak_heat_flux = 0.0
    peak_mach = 0.0
    peak_q_pa = 0.0
    peak_decel_g = 0.0
    min_srp_drag_mult = 1.0
    srp_ignited = False
    terminal_single = False
    srp_ignition_mach = 0.0
    srp_ignition_alt_m = 0.0
    cmd_thrust_n = 0.0
    cmd_dir_w = retro0.copy()
    phase_id = 0
    trace: list[list[float]] = []

    lat_rad = radians(sc.latitude_deg)
    omega_mars_enu = np.array(
        [0.0, MARS_OMEGA_RAD_S * cos(lat_rad), MARS_OMEGA_RAD_S * sin(lat_rad)],
        dtype=np.float64,
    )

    outcome = "unknown"
    passed = False
    catastrophic = False
    flight_time_s = 0.0
    td_pos_err = 0.0
    td_vz = 0.0
    td_vh = 0.0
    td_tilt = 0.0
    td_rate = 0.0

    for step in range(max_steps):
        t = step * dt
        h_foot = float(pos[2]) - foot_offset_m
        rho, _p_pa, temp_k, a_ms = mars_atmosphere_at(max(0.0, h_foot), sc.density_scale)
        wind_w = _mars_wind_at(max(0.0, h_foot), t, sc)
        v_air = vel - wind_w
        v_air_mag = float(np.linalg.norm(v_air))
        mach = v_air_mag / max(a_ms, 1.0)
        q_pa = 0.5 * rho * v_air_mag * v_air_mag
        mass = sc.dry_mass_kg + max(0.0, prop_kg)
        g_loc = mars_gravity_at(max(0.0, h_foot))

        peak_mach = max(peak_mach, mach)
        peak_q_pa = max(peak_q_pa, q_pa)

        q_dot = MARS_SUTTON_GRAVES_K * sqrt(rho / 1.55) * (v_air_mag**3)
        peak_heat_flux = max(peak_heat_flux, q_dot)
        q_rad = 0.85 * 5.670374419e-8 * (tps_temp_k**4 - temp_k**4)
        tps_temp_k = _clamp(tps_temp_k + dt * (q_dot - q_rad) / (18.5 * 950.0), 140.0, 2600.0)
        peak_tps_temp_k = max(peak_tps_temp_k, tps_temp_k)

        if h_foot <= 0.0 and float(vel[2]) < 0.0:
            r_wb_td = quat_to_rotmat(quat)
            flight_time_s = t
            td_pos_err = hypot(float(pos[0]), float(pos[1]))
            td_vz = max(0.0, -float(vel[2]))
            td_vh = hypot(float(vel[0]), float(vel[1]))
            td_tilt = degrees(acos(_clamp(float(r_wb_td[2, 2]), -1.0, 1.0)))
            td_rate = degrees(float(np.linalg.norm(omega)))
            prop_rem = max(0.0, prop_kg)
            passed = bool(
                td_pos_err <= 2.0
                and td_vz <= 1.5
                and td_vh <= 0.5
                and td_tilt <= 3.0 + sc.regolith_slope_deg
                and td_rate <= 2.0
                and peak_decel_g <= 5.5
                and peak_tps_temp_k <= 1_550.0
                and srp_ignition_mach >= 1.5
                and prop_rem >= 500.0
            )
            catastrophic = bool(td_vz > 6.0 or td_tilt > 18.0 or td_pos_err > 100.0)
            outcome = "mars_crash" if catastrophic else "mars_landed"
            break

        if (step % 2) == 0:
            dust_n = sc.sensor_noise_scale * (
                1.0 + 0.5 * _clamp(sc.dust_opacity_tau - 0.5, 0.0, 2.5)
            )
            pos_sig = (0.015 * dust_n) if h_foot < 150.0 else (0.12 * dust_n)
            vel_sig = (0.010 * dust_n) if h_foot < 150.0 else (0.05 * dust_n)
            p_est = np.array(
                [
                    float(pos[0]) + pos_sig * rng.next_normal(),
                    float(pos[1]) + pos_sig * rng.next_normal(),
                    max(0.0, h_foot + 0.015 * dust_n * rng.next_normal()),
                ],
                dtype=np.float64,
            )
            v_est = np.array(
                [
                    float(vel[0]) + vel_sig * rng.next_normal(),
                    float(vel[1]) + vel_sig * rng.next_normal(),
                    float(vel[2]) + vel_sig * rng.next_normal(),
                ],
                dtype=np.float64,
            )

            spd_est = float(np.linalg.norm(v_est))
            a_srp3_nom = 0.72 * (3.0 * single_max_thrust_n) / max(mass, 1.0)
            stop_dist = (spd_est * spd_est) / (2.0 * max(a_srp3_nom - g_loc, 4.0))
            range_to_pad = hypot(hypot(float(p_est[0]), float(p_est[1])), float(p_est[2]))

            if (not srp_ignited) and (
                range_to_pad <= 1.55 * stop_dist + 1_500.0 or float(p_est[2]) <= 5_800.0
            ):
                srp_ignited = True
                phase_id = 1
                srp_ignition_mach = mach
                srp_ignition_alt_m = h_foot
            r_xy_est = hypot(float(p_est[0]), float(p_est[1]))
            v_xy_est = hypot(float(v_est[0]), float(v_est[1]))
            if (
                srp_ignited
                and (not terminal_single)
                and (float(p_est[2]) <= 280.0 and r_xy_est <= 18.0 and v_xy_est <= 3.5)
            ):
                terminal_single = True
                phase_id = 2
            if srp_ignited and (not terminal_single) and float(p_est[2]) <= 45.0:
                terminal_single = True
                phase_id = 2

            if not srp_ignited:
                cmd_thrust_n = 0.0
                cmd_dir_w = -v_est / max(spd_est, 1.0)
            elif not terminal_single:
                n_eng = (
                    3
                    if (
                        (spd_est > 155.0 and float(v_est[2]) < -35.0)
                        or (float(p_est[2]) < 520.0 and float(v_est[2]) < -55.0)
                    )
                    else 1
                )
                hold_divert = float(p_est[2]) < 620.0 and (r_xy_est > 16.0 or v_xy_est > 3.2)
                if hold_divert:
                    z_hold = 240.0
                    az_hold = _clamp(
                        g_loc + 0.14 * (z_hold - float(p_est[2])) - 1.05 * float(v_est[2]),
                        0.35 * g_loc,
                        16.0,
                    )
                    vx_des = 0.0
                    vy_des = 0.0
                    if r_xy_est > 0.25:
                        v_mag = min(32.0, sqrt(2.0 * 1.8 * r_xy_est))
                        vx_des = -v_mag * (float(p_est[0]) / r_xy_est)
                        vy_des = -v_mag * (float(p_est[1]) / r_xy_est)
                    ax = 1.35 * (vx_des - float(v_est[0]))
                    ay = 1.35 * (vy_des - float(v_est[1]))
                    a_xy_n = hypot(ax, ay)
                    a_xy_cap = min(9.5, az_hold * tan(radians(42.0)))
                    if a_xy_n > a_xy_cap and a_xy_n > 1e-9:
                        ax *= a_xy_cap / a_xy_n
                        ay *= a_xy_cap / a_xy_n
                    a_cmd = np.array([ax, ay, az_hold], dtype=np.float64)
                else:
                    z_gate = 120.0
                    vz_gate = -12.0
                    p_gate = np.array([0.0, 0.0, z_gate], dtype=np.float64)
                    v_gate = np.array([0.0, 0.0, vz_gate], dtype=np.float64)
                    dp = p_gate - p_est
                    dv = v_gate - v_est
                    t_go_z = (
                        2.0
                        * max(0.0, float(p_est[2]) - z_gate)
                        / max(-float(v_est[2]) - vz_gate, 14.0)
                    )
                    t_go_xy = 2.0 * r_xy_est / max(v_xy_est + 6.0, 8.0)
                    t_go = _clamp(max(t_go_z, t_go_xy), 4.5, 62.0)
                    a_cmd = np.array(
                        [
                            6.0 * (dp[0] - v_est[0] * t_go) / (t_go * t_go) - 2.0 * dv[0] / t_go,
                            6.0 * (dp[1] - v_est[1] * t_go) / (t_go * t_go) - 2.0 * dv[1] / t_go,
                            max(
                                0.25 * g_loc,
                                6.0 * (dp[2] - v_est[2] * t_go) / (t_go * t_go)
                                - 2.0 * dv[2] / t_go
                                + g_loc,
                            ),
                        ],
                        dtype=np.float64,
                    )
                a_mag = float(np.linalg.norm(a_cmd))
                a_cap = min(4.2 * G0, (n_eng * single_max_thrust_n) / mass)
                a_min = (n_eng * single_min_thrust_n) / mass
                a_clamped = _clamp(a_mag, a_min, a_cap)
                cmd_thrust_n = (a_clamped * mass) if prop_kg > 1.0 else 0.0
                if a_mag > 1e-6:
                    cmd_dir_w = a_cmd / a_mag
            else:
                h_c = max(0.0, float(p_est[2]))
                v_td = 0.65
                a_v_nom = 1.40
                v_ref_down = (
                    v_td + (sqrt(v_td * v_td + 2.0 * a_v_nom * 14.0) - v_td) * (h_c / 14.0)
                    if h_c <= 14.0
                    else sqrt(v_td * v_td + 2.0 * a_v_nom * h_c)
                )
                vz_down = -float(v_est[2])
                az_net = _clamp(
                    a_v_nom * _smoothstep(h_c / 8.0) + 2.2 * (vz_down - v_ref_down),
                    -1.4,
                    14.0,
                )
                az_cmd = max(0.50 * g_loc, az_net + g_loc)
                t_rem = 2.0 * h_c / max(vz_down + v_td, 1.2)
                if h_c > 6.0:
                    t_al = _clamp(t_rem, 2.2, 22.0)
                    ax_c = -6.5 * float(p_est[0]) / (t_al * t_al) - 5.4 * float(v_est[0]) / t_al
                    ay_c = -6.5 * float(p_est[1]) / (t_al * t_al) - 5.4 * float(v_est[1]) / t_al
                elif h_c > 2.2:
                    fade = _smoothstep((h_c - 2.2) / 3.8)
                    ax_c = fade * (-0.30 * float(p_est[0]) - 2.0 * float(v_est[0]))
                    ay_c = fade * (-0.30 * float(p_est[1]) - 2.0 * float(v_est[1]))
                else:
                    ax_c = 0.0
                    ay_c = 0.0
                max_tilt_rad = (
                    radians(2.2)
                    if h_c < 6.0
                    else radians(24.0 * _smoothstep((h_c - 5.0) / 18.0) + 2.2)
                )
                max_a_xy = az_cmd * (sin(max_tilt_rad) / cos(max_tilt_rad))
                a_xy_n = hypot(ax_c, ay_c)
                if a_xy_n > max_a_xy and a_xy_n > 1e-9:
                    ax_c *= max_a_xy / a_xy_n
                    ay_c *= max_a_xy / a_xy_n
                a_tot = np.array([ax_c, ay_c, az_cmd], dtype=np.float64)
                a_tot_n = float(np.linalg.norm(a_tot))
                cmd_thrust_n = (
                    _clamp(a_tot_n * mass, single_min_thrust_n, single_max_thrust_n)
                    if prop_kg > 1.0
                    else 0.0
                )
                if a_tot_n > 1e-6:
                    cmd_dir_w = a_tot / a_tot_n

        if record_trace and (step % 10) == 0:
            trace.append(
                [
                    t,
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    float(vel[0]),
                    float(vel[1]),
                    float(vel[2]),
                    float(quat[0]),
                    float(quat[1]),
                    float(quat[2]),
                    float(quat[3]),
                    cmd_thrust_n / (3.0 * single_max_thrust_n),
                    mach,
                    tps_temp_k,
                    float(phase_id),
                ]
            )

        thr_act = (cmd_thrust_n * sc.thrust_scale) if prop_kg > 0.0 else 0.0
        q_des = _pointing_dir_to_quat_wxyz(cmd_dir_w)

        def _deriv(
            p_in: np.ndarray,
            v_in: np.ndarray,
            q_in_w: np.ndarray,
            om_in: np.ndarray,
            pr_in: float,
            t_in: float,
            _thr_act: float = thr_act,
            _q_des: np.ndarray = q_des,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
            h_in = max(0.0, float(p_in[2]) - foot_offset_m)
            rho_i, _, _, a_i = mars_atmosphere_at(h_in, sc.density_scale)
            w_in = _mars_wind_at(h_in, t_in, sc)
            va = v_in - w_in
            va_mag = float(np.linalg.norm(va))
            m_in = va_mag / max(a_i, 1.0)
            q_dyn = 0.5 * rho_i * va_mag * va_mag
            m_tot = sc.dry_mass_kg + max(0.0, pr_in)
            r_wb = quat_to_rotmat(q_in_w)
            zb_w = r_wb[:, 2]

            t_now = _thr_act if pr_in > 0.0 else 0.0
            c_t = (t_now / (q_dyn * ref_area_m2)) if q_dyn > 1.0 else 0.0
            srp_mult = mars_srp_drag_multiplier(m_in, c_t)
            cd0 = (
                0.85
                + 0.60 * exp(-((m_in - 1.15) ** 2) / 0.12)
                + 0.30 * _smoothstep((m_in - 1.2) / 0.8)
            )
            f_drag = (
                (-q_dyn * ref_area_m2 * cd0 * srp_mult / va_mag) * va
                if va_mag > 1e-6
                else np.zeros(3, dtype=np.float64)
            )
            f_non_g = f_drag + zb_w * t_now
            g_dec = float(np.linalg.norm(f_non_g)) / max(m_tot * G0, 1.0)
            g_i = mars_gravity_at(h_in)
            a_cor = -2.0 * np.cross(omega_mars_enu, v_in)
            dv_dt = np.array(
                [
                    f_non_g[0] / m_tot + a_cor[0],
                    f_non_g[1] / m_tot + a_cor[1],
                    f_non_g[2] / m_tot - g_i + a_cor[2],
                ],
                dtype=np.float64,
            )

            q_err = quat_multiply_wxyz(quat_conjugate_wxyz(q_in_w), _q_des)
            sign_e = 1.0 if float(q_err[0]) >= 0.0 else -1.0
            e_vec = 2.0 * sign_e * q_err[1:4]
            i_lat = m_tot * (body_len_m * body_len_m / 12.0 + body_rad_m * body_rad_m / 4.0)
            i_roll = 0.5 * m_tot * body_rad_m * body_rad_m
            wn = 2.6 if t_now > 1_000.0 else 1.5
            zeta = 0.92
            buf_scale = (
                q_dyn * _smoothstep((m_in - 0.9) / 0.6) * (0.35 if t_now > 1_000.0 else 0.08)
            )
            tau_buf = np.array(
                [buf_scale * sin(11.3 * t_in + 0.5), buf_scale * cos(9.7 * t_in + 1.1), 0.0],
                dtype=np.float64,
            )
            tau_cap = 900_000.0 if t_now > 1_000.0 else 120_000.0
            dom_dt = np.array(
                [
                    (
                        _clamp(
                            i_lat * (wn * wn * e_vec[0] - 2.0 * zeta * wn * om_in[0]),
                            -tau_cap,
                            tau_cap,
                        )
                        + tau_buf[0]
                    )
                    / i_lat,
                    (
                        _clamp(
                            i_lat * (wn * wn * e_vec[1] - 2.0 * zeta * wn * om_in[1]),
                            -tau_cap,
                            tau_cap,
                        )
                        + tau_buf[1]
                    )
                    / i_lat,
                    _clamp(
                        i_roll * (1.8 * 1.8 * e_vec[2] - 2.0 * 0.9 * 1.8 * om_in[2]),
                        -50_000.0,
                        50_000.0,
                    )
                    / i_roll,
                ],
                dtype=np.float64,
            )
            ox, oy, oz = float(om_in[0]), float(om_in[1]), float(om_in[2])
            qw, qx, qy, qz = (
                float(q_in_w[0]),
                float(q_in_w[1]),
                float(q_in_w[2]),
                float(q_in_w[3]),
            )
            dq_dt = np.array(
                [
                    0.5 * (-qx * ox - qy * oy - qz * oz),
                    0.5 * (qw * ox + qy * oz - qz * oy),
                    0.5 * (qw * oy - qx * oz + qz * ox),
                    0.5 * (qw * oz + qx * oy - qy * ox),
                ],
                dtype=np.float64,
            )
            dpr_dt = (-t_now / (isp_mars * G0)) if t_now > 0.0 else 0.0
            return v_in.copy(), dv_dt, dq_dt, dom_dt, dpr_dt, g_dec, srp_mult

        k1 = _deriv(pos, vel, quat, omega, prop_kg, t)
        k2 = _deriv(
            pos + 0.5 * dt * k1[0],
            vel + 0.5 * dt * k1[1],
            normalize_quat_wxyz(quat + 0.5 * dt * k1[2], canonical=True),
            omega + 0.5 * dt * k1[3],
            max(0.0, prop_kg + 0.5 * dt * k1[4]),
            t + 0.5 * dt,
        )
        k3 = _deriv(
            pos + 0.5 * dt * k2[0],
            vel + 0.5 * dt * k2[1],
            normalize_quat_wxyz(quat + 0.5 * dt * k2[2], canonical=True),
            omega + 0.5 * dt * k2[3],
            max(0.0, prop_kg + 0.5 * dt * k2[4]),
            t + 0.5 * dt,
        )
        k4 = _deriv(
            pos + dt * k3[0],
            vel + dt * k3[1],
            normalize_quat_wxyz(quat + dt * k3[2], canonical=True),
            omega + dt * k3[3],
            max(0.0, prop_kg + dt * k3[4]),
            t + dt,
        )

        peak_decel_g = max(peak_decel_g, k1[5])
        if srp_ignited:
            min_srp_drag_mult = min(min_srp_drag_mult, k1[6])

        pos = pos + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        vel = vel + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        quat = normalize_quat_wxyz(
            quat + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]), canonical=True
        )
        omega = omega + (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        prop_kg = max(0.0, prop_kg + (dt / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]))

    if outcome == "unknown":
        outcome = "mars_timeout"
        catastrophic = True
        passed = False

    prop_rem = max(0.0, prop_kg)
    summary = {
        "version": "dm100_3d_mars_srp_v40",
        "scenario": sc.name,
        "mission_mode": "MARS_SRP",
        "requirements_passed": passed,
        "catastrophic_failure": catastrophic,
        "outcome": outcome,
        "flight_time_s": flight_time_s,
        "position_error_m": td_pos_err,
        "vertical_foot_speed_m_s": td_vz,
        "horizontal_foot_speed_m_s": td_vh,
        "tilt_deg": td_tilt,
        "contact_rate_deg_s": td_rate,
        "main_remaining_kg": prop_rem,
        "propellant_used_fraction": 1.0 - prop_rem / max(sc.init_propellant_kg, 1.0),
        "srp_ignition_mach": srp_ignition_mach,
        "srp_ignition_alt_m": srp_ignition_alt_m,
        "peak_mach": peak_mach,
        "peak_dynamic_pressure_pa": peak_q_pa,
        "peak_recovery_g": peak_decel_g,
        "peak_tps_temp_k": peak_tps_temp_k,
        "peak_heat_flux_w_m2": peak_heat_flux,
        "min_srp_drag_mult": min_srp_drag_mult,
        "final_pos_enu_m": [float(pos[0]), float(pos[1]), float(pos[2])],
        "regolith_slope_deg": sc.regolith_slope_deg,
        "dust_opacity_tau": sc.dust_opacity_tau,
        "suite_metadata": dict(sc.metadata),
    }
    return summary, trace


def run_mars_srp_3d(
    sc: MarsSrpScenario3D, *, record_trace: bool = False
) -> tuple[dict[str, Any], list[list[float]]]:
    """Run a 6DOF Mars 0.38g SRP EDL flight using C++20 when active, else Python reference."""
    from dm100_3d._backend import get_cpp_backend

    cpp = get_cpp_backend()
    if cpp is not None and hasattr(cpp, "run_mars_srp_episode_cpp"):
        summary, trace = cpp.run_mars_srp_episode_cpp(sc, bool(record_trace))
        return dict(summary), [list(row) for row in trace]
    return run_mars_srp_episode_py(sc, record_trace=record_trace)
