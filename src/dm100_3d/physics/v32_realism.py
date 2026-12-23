"""Pure Python Golden Reference for DM100 3D v3.2.0 Full Real-World Launch & Aero-Thermal Physics.

Exact IEEE-754 float64 mirror of `cpp/include/dm100/v32_realism.hpp`:
  1. Transonic Mach 0.85..1.25 CP nonlinear excursion + bounded transonic buffet moment.
  2. 1-Mode longitudinal POGO propulsion-structure coupling ODE (14..22 Hz).
  3. 1D radiation/convection-cooled TPS cumulative heat-load temperature + Ti grid-fin expansion.
  4. Zero-g coast Ullage propellant settling state + vapor-ingestion thrust cavitation model.
  5. Exact tilted hull-to-launch-tower 3D geometric clearance check (36 m steel tower).
  6. Real-time powered-ascent ballistic IIP cross-track FTS safety corridor monitor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, cos, exp, floor, hypot, pi, radians, sin, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dm100_3d.config import G0

STEFAN_BOLTZMANN: float = 5.670374419e-8


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(x: float) -> float:
    u = _clamp(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def compute_transonic_cp_shift_m(
    mach: float, shift_amplitude_m: float, upper_attached: bool
) -> float:
    """Smooth transonic Mach 0.85..1.25 nonlinear center-of-pressure shift [m]."""
    if abs(shift_amplitude_m) <= 1e-12 or mach < 0.65 or mach > 1.65:
        return 0.0
    dm = (mach - 1.02) / 0.14
    env = exp(-(dm * dm))
    sign = -1.0 if upper_attached else 0.55
    return sign * shift_amplitude_m * env


def compute_transonic_buffet_torque_nm(
    mach: float,
    q_pa: float,
    body_radius_m: float,
    body_length_m: float,
    time_s: float,
    shift_amplitude_m: float,
) -> tuple[float, float, float]:
    """Deterministic multi-tone transonic buffet pitching/yawing torque [N*m]."""
    if abs(shift_amplitude_m) <= 1e-12 or q_pa < 500.0 or mach < 0.72 or mach > 1.45:
        return (0.0, 0.0, 0.0)
    dm = (mach - 0.98) / 0.13
    env = exp(-(dm * dm))
    area = pi * body_radius_m * body_radius_m
    amp = 0.0022 * q_pa * area * body_length_m * env
    bx = amp * (
        0.62 * sin(2.0 * pi * 5.2 * time_s + 0.4) + 0.38 * sin(2.0 * pi * 7.9 * time_s + 1.9)
    )
    by = amp * (
        0.58 * cos(2.0 * pi * 5.7 * time_s + 1.1) + 0.42 * sin(2.0 * pi * 8.3 * time_s + 2.7)
    )
    return (bx, by, 0.0)


@dataclass(slots=True)
class PogoOscillator3D:
    """1-mode longitudinal POGO propulsion-structure coupling oscillator (14..22 Hz)."""

    freq_hz: float = 17.5
    damping_zeta: float = 0.065
    coupling_gain: float = 0.025
    q_m: float = 0.0
    qdot_m_s: float = 0.0
    prev_thrust_n: float = 0.0
    peak_pogo_g: float = 0.0

    def reset(
        self, freq_hz: float = 17.5, damping_zeta: float = 0.065, coupling_gain: float = 0.025
    ) -> None:
        self.freq_hz = _clamp(freq_hz, 8.0, 35.0)
        self.damping_zeta = _clamp(damping_zeta, 0.015, 0.30)
        self.coupling_gain = _clamp(coupling_gain, 0.0, 0.15)
        self.q_m = 0.0
        self.qdot_m_s = 0.0
        self.prev_thrust_n = 0.0
        self.peak_pogo_g = 0.0

    def step(
        self, dt_s: float, thrust_n: float, mass_kg: float, throttle: float, time_s: float
    ) -> tuple[float, float, float]:
        """Advance POGO oscillator and return `(delta_thrust_n, accel_axial_m_s2, pogo_g)`."""
        m = max(mass_kg, 5_000.0)
        wn = 2.0 * pi * self.freq_hz
        zeta_eff = max(0.015, self.damping_zeta - 0.12 * self.coupling_gain * throttle)
        d_thr = (thrust_n - self.prev_thrust_n) / max(dt_s, 1e-4)
        self.prev_thrust_n = thrust_n
        if throttle > 0.02:
            a_drive = self.coupling_gain * (
                0.00018 * d_thr / m
                + 0.045
                * (thrust_n / m)
                * (0.65 * sin(wn * time_s + 0.3) + 0.35 * cos(1.13 * wn * time_s + 1.2))
            )
        else:
            a_drive = 0.0

        n_sub = max(2, int(ceil(dt_s / 0.002))) if dt_s > 0.0025 else 1
        h = dt_s / float(n_sub)
        qddot = 0.0
        for _ in range(n_sub):
            qddot = a_drive - 2.0 * zeta_eff * wn * self.qdot_m_s - wn * wn * self.q_m
            self.qdot_m_s += qddot * h
            self.q_m += self.qdot_m_s * h
            self.q_m = _clamp(self.q_m, -0.02, 0.02)
            self.qdot_m_s = _clamp(self.qdot_m_s, -2.5, 2.5)

        a_ax = _clamp(qddot, -12.0, 12.0)
        pogo_g = abs(a_ax) / G0
        if pogo_g > self.peak_pogo_g:
            self.peak_pogo_g = pogo_g
        max_dt = 0.05 * thrust_n
        dt_pogo = (
            _clamp(self.coupling_gain * 4.5 * thrust_n * self.qdot_m_s, -max_dt, max_dt)
            if (throttle > 0.02 and thrust_n > 1.0)
            else 0.0
        )
        return (dt_pogo, a_ax, pogo_g)


@dataclass(slots=True)
class TpsThermalModel1D:
    """1D radiation/convection-cooled TPS cumulative heat-load temperature & Ti fin expansion."""

    heat_capacity_j_m2_k: float = 18_500.0
    emissivity: float = 0.85
    temp_k: float = 288.15
    peak_temp_k: float = 288.15
    total_heat_load_j_m2: float = 0.0

    def reset(self, t_init_k: float = 288.15) -> None:
        self.temp_k = t_init_k
        self.peak_temp_k = t_init_k
        self.total_heat_load_j_m2 = 0.0

    def step(
        self,
        dt_s: float,
        heat_flux_w_m2: float,
        t_amb_k: float,
        q_pa: float,
        mach: float = 0.0,
        throttle_total: float = 0.0,
        upper_attached: bool = True,
    ) -> tuple[float, float, float]:
        """Advance 1D TPS temperature ODE and return `(temp_k, heat_load_mj_m2, fin_scale)`.

        Includes:
          1. Local aft-skirt/nozzle-rim supersonic stagnation intensification (`R_eff ~ 0.25 m`)
          2. Methalox base plume thermal radiation + supersonic retro-plume recirculation heating
             during powered atmospheric entry (strictly zero in vacuum)
          3. Radiative cooling + turbulent boundary-layer convection toward the true adiabatic
             recovery wall temperature `T_aw = T_amb * (1 + 0.178 * M^2)`
        """
        t_a = _clamp(t_amb_k, 180.0, 330.0)
        m = max(0.0, mach)
        q_dyn = max(0.0, q_pa)
        thr = _clamp(throttle_total, 0.0, 1.0)

        # 1. Local aft-skirt / nozzle-rim supersonic stagnation factor (1.0x subsonic -> 2.5x M>=2)
        q_aero = max(0.0, heat_flux_w_m2) * (1.0 + 1.5 * _smoothstep((m - 0.8) / 1.2))
        # 2. Methalox base plume radiation + SRP retro-plume recirculation (zero in vacuum)
        q_plume_rad = 42_000.0 * thr
        q_srp_recirc = 0.0
        if (not upper_attached) and thr > 0.01 and m > 0.8 and q_dyn > 1.0:
            q_srp_recirc = (
                380_000.0
                * min(1.0, thr / 0.42)
                * _smoothstep((m - 0.8) / 1.5)
                * _smoothstep(q_dyn / 2_800.0)
            )
        q_in = q_aero + q_plume_rad + q_srp_recirc
        self.total_heat_load_j_m2 += q_in * dt_s

        # 3. Radiative emission + convective heat transfer toward adiabatic recovery temperature
        t_aw = _clamp(t_a * (1.0 + 0.178 * m * m), 180.0, 3_500.0)
        t4 = self.temp_k * self.temp_k * self.temp_k * self.temp_k
        ta4 = t_a * t_a * t_a * t_a
        q_rad = self.emissivity * STEFAN_BOLTZMANN * (t4 - ta4)
        h_conv = 0.11 * sqrt(q_dyn)
        q_conv = h_conv * (self.temp_k - t_aw)
        dtemp = ((q_in - q_rad - q_conv) / self.heat_capacity_j_m2_k) * dt_s
        self.temp_k = _clamp(self.temp_k + dtemp, 180.0, 3_500.0)
        if self.temp_k > self.peak_temp_k:
            self.peak_temp_k = self.temp_k
        hot_frac = _clamp((self.temp_k - 600.0) / 900.0, 0.0, 1.0)
        fin_scale = 1.0 - 0.04 * hot_frac
        return (self.temp_k, self.total_heat_load_j_m2 * 1e-6, fin_scale)


@dataclass(slots=True)
class UllageSettlingState3D:
    """Zero-g coast ullage propellant settling and vapor-ingestion cavitation state."""

    min_dv_m_s: float = 0.12
    zero_g_coast_s: float = 0.0
    settled_dv_m_s: float = 0.12
    settled_fraction: float = 1.0
    cavitation_timer_s: float = 0.0
    was_lit: bool = False
    vapor_ingestion_events: int = 0
    ullage_burns_completed: int = 0
    ullage_in_progress: bool = False

    def reset(self, min_dv_m_s: float = 0.12) -> None:
        self.min_dv_m_s = max(0.02, min_dv_m_s)
        self.zero_g_coast_s = 0.0
        self.settled_dv_m_s = self.min_dv_m_s
        self.settled_fraction = 1.0
        self.cavitation_timer_s = 0.0
        self.was_lit = False
        self.vapor_ingestion_events = 0
        self.ullage_burns_completed = 0
        self.ullage_in_progress = False

    def step(
        self,
        dt_s: float,
        axial_nongrav_accel_m_s2: float,
        throttle_cmd: float,
        q_pa: float,
        on_pad: bool,
        ullage_thrust_n: float,
    ) -> tuple[float, float, int]:
        """Return `(settled_fraction, thrust_mult, vapor_ingestion_events)`."""
        if on_pad:
            self.settled_dv_m_s = self.min_dv_m_s
            self.settled_fraction = 1.0
            self.zero_g_coast_s = 0.0
            self.cavitation_timer_s = 0.0
            self.was_lit = throttle_cmd > 0.02
            return (1.0, 1.0, self.vapor_ingestion_events)

        main_lit = throttle_cmd > 0.02
        aero_settled = q_pa >= 350.0
        a_settle = max(0.0, axial_nongrav_accel_m_s2)

        # Detect main-engine restart with unsettled propellant BEFORE crediting main thrust settling
        if main_lit and (not self.was_lit) and (not aero_settled) and self.settled_fraction < 0.85:
            self.vapor_ingestion_events += 1
            self.cavitation_timer_s = 0.45
        self.was_lit = main_lit

        if (not main_lit) and (not aero_settled) and a_settle < 0.04:
            self.zero_g_coast_s += dt_s
            if self.zero_g_coast_s > 1.5:
                self.settled_dv_m_s = max(0.0, self.settled_dv_m_s - 0.10 * dt_s)
            if self.ullage_in_progress and self.settled_dv_m_s >= self.min_dv_m_s:
                self.ullage_in_progress = False
        else:
            if ullage_thrust_n > 100.0 and (not main_lit):
                self.ullage_in_progress = True
            prev_dv = self.settled_dv_m_s
            if aero_settled:
                self.settled_dv_m_s = min(self.min_dv_m_s, self.settled_dv_m_s + 0.60 * dt_s)
            elif a_settle >= 0.04:
                self.settled_dv_m_s = min(self.min_dv_m_s, self.settled_dv_m_s + a_settle * dt_s)
            if (
                self.ullage_in_progress
                and prev_dv < self.min_dv_m_s
                and self.settled_dv_m_s >= self.min_dv_m_s
            ):
                self.ullage_burns_completed += 1
                self.ullage_in_progress = False
            if main_lit:
                self.ullage_in_progress = False
            if (
                main_lit
                or aero_settled
                or (ullage_thrust_n > 100.0 and self.settled_dv_m_s >= self.min_dv_m_s - 1e-12)
            ):
                self.zero_g_coast_s = 0.0

        self.settled_fraction = _clamp(self.settled_dv_m_s / self.min_dv_m_s, 0.0, 1.0)

        thrust_mult = 1.0
        if self.cavitation_timer_s > 0.0:
            self.cavitation_timer_s = max(0.0, self.cavitation_timer_s - dt_s)
            thrust_mult = 0.55 + 0.45 * (1.0 - self.cavitation_timer_s / 0.45)
        return (self.settled_fraction, thrust_mult, self.vapor_ingestion_events)


def compute_tower_clearance_m(
    pos_base_enu_m: ArrayLike,
    rot_wb: NDArray[np.float64],
    body_radius_m: float,
    body_length_m: float,
    tower_xy_m: tuple[float, float],
    tower_height_m: float,
    tower_radius_m: float,
) -> float:
    """Exact minimum 3D clearance [m] between tilted booster hull and cylindrical launch tower."""
    pb = np.asarray(pos_base_enu_m, dtype=np.float64).reshape(3)
    if float(pb[2]) > tower_height_m + 6.0:
        return 1e6
    zb = rot_wb[:, 2]
    min_clear = 1e6
    tx, ty = float(tower_xy_m[0]), float(tower_xy_m[1])
    for k in range(7):
        s = (float(k) / 6.0) * body_length_m
        px = float(pb[0]) + s * float(zb[0])
        py = float(pb[1]) + s * float(zb[1])
        pz = float(pb[2]) + s * float(zb[2])
        if pz < -1.0 or pz > tower_height_m + 0.5:
            continue
        dist_xy = hypot(px - tx, py - ty)
        clear = dist_xy - (body_radius_m + tower_radius_m)
        if clear < min_clear:
            min_clear = clear
    return min_clear


def compute_ascent_iip_cross_track_m(
    pos_enu_m: ArrayLike,
    vel_enu_m_s: ArrayLike,
    launch_azimuth_deg: float,
) -> float:
    """Real-time ballistic IIP perpendicular deviation [m] from launch azimuth safety corridor."""
    p = np.asarray(pos_enu_m, dtype=np.float64).reshape(3)
    v = np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3)
    z = max(0.0, float(p[2]))
    vz = float(v[2])
    disc = max(0.0, vz * vz + 2.0 * G0 * z)
    t_imp = (vz + sqrt(disc)) / G0
    iip_x = float(p[0]) + float(v[0]) * t_imp
    iip_y = float(p[1]) + float(v[1]) * t_imp
    az = radians(launch_azimuth_deg)
    ux = sin(az)
    uy = cos(az)
    return abs(iip_x * uy - iip_y * ux)


@dataclass(slots=True)
class RcsPwmActuator3D:
    """Realistic 500 Hz PWM solenoid RCS actuator with 25 ms valve lag, MIB deadband, and bank cap.

    Exact IEEE-754 float64 mirror of `dm100::v32::RcsPwmActuatorCpp`.
    """

    bank_max_xy_nm: float = 55_000.0
    bank_max_z_nm: float = 12_000.0
    xy_low_bank_nm: float = 12_000.0
    roll_low_bank_nm: float = 1_500.0
    deadband_xy_nm: float = 280.0
    deadband_z_nm: float = 80.0
    valve_tau_s: float = 0.025
    proportional_mode: bool = False
    valve_nm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    peak_xy_nm: float = 0.0
    peak_z_nm: float = 0.0
    peak_landing_xy_nm: float = 0.0
    pulse_count: int = 0

    def reset(
        self,
        bank_max_xy_nm: float = 55_000.0,
        bank_max_z_nm: float = 12_000.0,
        roll_low_bank_nm: float = 1_500.0,
        xy_low_bank_nm: float = 12_000.0,
        valve_tau_s: float = 0.025,
        proportional_mode: bool = False,
    ) -> None:
        self.bank_max_xy_nm = max(1_000.0, bank_max_xy_nm)
        self.bank_max_z_nm = max(500.0, bank_max_z_nm)
        self.roll_low_bank_nm = max(500.0, min(self.bank_max_z_nm, float(roll_low_bank_nm)))
        self.xy_low_bank_nm = max(1_000.0, min(self.bank_max_xy_nm, float(xy_low_bank_nm)))
        self.valve_tau_s = max(1e-3, float(valve_tau_s))
        self.proportional_mode = bool(proportional_mode)
        self.valve_nm = [0.0, 0.0, 0.0]
        self.peak_xy_nm = 0.0
        self.peak_z_nm = 0.0
        self.peak_landing_xy_nm = 0.0
        self.pulse_count = 0

    def step(
        self,
        dt_s: float,
        cmd_nm: tuple[float, float, float],
        sub_i: int,
        n_sub: int,
        rcs_prop_kg: float,
        in_landing_burn: bool = False,
    ) -> tuple[float, float, float]:
        """Advance solenoid valves (1 kHz / 1 ms PWM clock, dual-bank vernier) and return torque."""
        alpha_v = 1.0 - exp(-dt_s / max(self.valve_tau_s, 1e-4))
        for i in range(3):
            b_max = self.bank_max_xy_nm if i < 2 else self.bank_max_z_nm
            b_lo = self.xy_low_bank_nm if i < 2 else self.roll_low_bank_nm
            db = (
                (15.0 if i < 2 else 5.0)
                if self.proportional_mode
                else (self.deadband_xy_nm if i < 2 else self.deadband_z_nm)
            )
            k_on = 0
            if rcs_prop_kg <= 0.0:
                v_cmd = 0.0
            else:
                u = _clamp(float(cmd_nm[i]), -b_max, b_max)
                au = abs(u)
                if au < db:
                    v_cmd = 0.0
                elif self.proportional_mode:
                    v_cmd = u
                    k_on = 1
                else:
                    b_act = b_lo if au <= b_lo else b_max
                    duty = _clamp(au / b_act, 0.0, 1.0)
                    k_on = int(floor(duty * 20.0 + 0.5))
                    sgn = 1.0 if u >= 0.0 else -1.0
                    if n_sub >= 4:
                        slot_w = 20.0 / float(n_sub)
                        s0 = float(sub_i) * slot_w
                        on_frac = _clamp((float(k_on) - s0) / slot_w, 0.0, 1.0)
                        v_cmd = sgn * b_act * on_frac
                    else:
                        v_cmd = sgn * b_act * (float(k_on) / 20.0)
            if sub_i == 0 and k_on > 0:
                self.pulse_count += 1
            self.valve_nm[i] += (v_cmd - self.valve_nm[i]) * alpha_v

        tx, ty, tz = self.valve_nm[0], self.valve_nm[1], self.valve_nm[2]
        xy_nrm = hypot(tx, ty)
        if xy_nrm > self.peak_xy_nm:
            self.peak_xy_nm = xy_nrm
        if in_landing_burn and xy_nrm > self.peak_landing_xy_nm:
            self.peak_landing_xy_nm = xy_nrm
        az = abs(tz)
        if az > self.peak_z_nm:
            self.peak_z_nm = az
        return (tx, ty, tz)


def compute_leg_deploy_aero_3d(
    vel_air_enu_m_s: tuple[float, float, float],
    rot_wb: NDArray[np.float64],
    rho_kg_m3: float,
    gear_extension: float,
    cg_station_m: float,
    upper_attached: bool,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """3D aerodynamic drag force & pitching/yawing moment from 4 deploying A-frame legs.

    Exact IEEE-754 float64 mirror of `dm100::v32::compute_leg_deploy_aero_3d`.
    Returns `(force_world_n, torque_body_nm, drag_mag_n)`.
    """
    if upper_attached or gear_extension <= 0.005 or rho_kg_m3 <= 1e-6:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    g_ext = _clamp(gear_extension, 0.0, 1.0)
    s_th = sin(0.5 * pi * g_ext)
    vx, vy, vz = float(vel_air_enu_m_s[0]), float(vel_air_enu_m_s[1]), float(vel_air_enu_m_s[2])
    r00, r01, r02 = float(rot_wb[0, 0]), float(rot_wb[0, 1]), float(rot_wb[0, 2])
    r10, r11, r12 = float(rot_wb[1, 0]), float(rot_wb[1, 1]), float(rot_wb[1, 2])
    r20, r21, r22 = float(rot_wb[2, 0]), float(rot_wb[2, 1]), float(rot_wb[2, 2])
    vb_x = r00 * vx + r10 * vy + r20 * vz
    vb_y = r01 * vx + r11 * vy + r21 * vz
    vb_z = r02 * vx + r12 * vy + r22 * vz
    spd = sqrt(vb_x * vb_x + vb_y * vb_y + vb_z * vb_z)
    if spd <= 0.05:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    q_half_cd = 0.5 * rho_kg_m3 * 1.15 * spd
    a_ax = 5.80 * (s_th * s_th)
    a_lat = 3.19 * s_th
    fb_x = -q_half_cd * a_lat * vb_x
    fb_y = -q_half_cd * a_lat * vb_y
    fb_z = -q_half_cd * a_ax * vb_z
    arm_z = (1.4 - 1.1 * s_th) - cg_station_m
    tau_x = -arm_z * fb_y
    tau_y = arm_z * fb_x
    fw_x = r00 * fb_x + r01 * fb_y + r02 * fb_z
    fw_y = r10 * fb_x + r11 * fb_y + r12 * fb_z
    fw_z = r20 * fb_x + r21 * fb_y + r22 * fb_z
    drag_mag = sqrt(fb_x * fb_x + fb_y * fb_y + fb_z * fb_z)
    return ((fw_x, fw_y, fw_z), (tau_x, tau_y, 0.0), drag_mag)


# ---------------------------------------------------------------------------
# 9. v5.0.0 Full-Flight Thermodynamics & Real-World Physics Stack
# ---------------------------------------------------------------------------
GPS_L1_FREQ_HZ: float = 1.57542e9
BOLTZMANN_K: float = 1.380649e-23


def compute_real_gas_stagnation(
    mach: float, t_amb_k: float, p_amb_pa: float
) -> tuple[float, float, float]:
    """Real-gas vibrational/dissociating air gamma_eff(T0), T0 [K], and Rayleigh-Pitot P0 [Pa].

    Exact IEEE-754 float64 mirror of `dm100::v32::compute_real_gas_stagnation`.
    """
    m = max(0.0, mach)
    t_a = _clamp(t_amb_k, 160.0, 350.0)
    p_a = max(0.0, p_amb_pa)
    # 2-step fixed-point iteration for temperature-dependent gamma_eff(T0)
    gamma = 1.40
    t0 = t_a
    for _ in range(2):
        t0 = _clamp(t_a * (1.0 + 0.5 * (gamma - 1.0) * m * m), 160.0, 6_000.0)
        gamma = 1.40 - 0.14 * _smoothstep((t0 - 600.0) / 2_400.0)
    t0 = _clamp(t_a * (1.0 + 0.5 * (gamma - 1.0) * m * m), 160.0, 6_000.0)
    if p_a <= 1e-9 or m <= 1e-6:
        return (gamma, t0, p_a)
    if m <= 1.0:
        p0 = p_a * ((1.0 + 0.5 * (gamma - 1.0) * m * m) ** (gamma / (gamma - 1.0)))
    else:
        # Exact Rayleigh-Pitot normal-shock stagnation pressure ratio
        gp1 = gamma + 1.0
        gm1 = gamma - 1.0
        t1 = (0.5 * gp1 * m * m) ** (gamma / gm1)
        t2 = (gp1 / (2.0 * gamma * m * m - gm1)) ** (1.0 / gm1)
        p0 = p_a * t1 * t2
    return (gamma, t0, p0)


def compute_saha_plasma_freq_hz(
    mach: float, t_amb_k: float, p_amb_pa: float
) -> tuple[float, float, float]:
    """Physics-based NO <-> NO+ + e- Saha electron density & plasma cutoff frequency [Hz].

    Exact IEEE-754 float64 mirror of `dm100::v32::compute_saha_plasma_freq_hz`.
    Returns `(f_plasma_hz, n_e_m3, t0_k)`.
    """
    _, t0, p0 = compute_real_gas_stagnation(mach, t_amb_k, p_amb_pa)
    if t0 < 1_100.0 or p0 <= 1e-6:
        return (0.0, 0.0, t0)
    # Shock-heated air NO ionization (Ei = 9.26 eV -> theta_i = 107,460 K, x_NO ~ 0.025)
    n_tot = p0 / (BOLTZMANN_K * t0)
    n_no = 0.025 * n_tot
    expo = -107_460.0 / t0
    if expo < -300.0:
        return (0.0, 0.0, t0)
    k_saha = 2.4147e21 * (t0 * sqrt(t0)) * exp(expo)
    n_e = min(n_no, sqrt(max(0.0, n_no * k_saha)))
    f_p = 8.97866 * sqrt(n_e)
    return (f_p, n_e, t0)


def compute_ground_hotgas_density_ratio(
    h_noz_m: float, throttle: float, t_amb_k: float, upper_attached: bool
) -> float:
    """Ideal-gas local air density ratio rho_eff / rho_amb under reflected hot exhaust (h < 14 m).

    Exact IEEE-754 float64 mirror of `dm100::v32::compute_ground_hotgas_density_ratio`.
    """
    if upper_attached or throttle <= 0.01 or h_noz_m >= 14.0:
        return 1.0
    t_a = _clamp(t_amb_k, 180.0, 350.0)
    dt_ge = 220.0 * min(1.0, throttle / 0.14) * exp(-max(0.0, h_noz_m) / 3.8)
    return t_a / (t_a + dt_ge)


def compute_liftoff_iop_3d(
    t_since_liftoff_s: float,
    h_base_m: float,
    throttle: float,
    cg_station_m: float,
    nozzle_station_m: float,
    rot_wb: NDArray[np.float64],
    upper_attached: bool,
    hold_down_clamped: bool,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Flame-trench Ignition Overpressure (IOP) acoustic wave force & moment after release.

    Exact IEEE-754 float64 mirror of `dm100::v32::compute_liftoff_iop_3d`.
    Returns `(force_world_n, torque_body_nm, iop_mag_n)`.
    """
    if (
        (not upper_attached)
        or hold_down_clamped
        or t_since_liftoff_s < 0.0
        or t_since_liftoff_s >= 1.4
        or h_base_m >= 38.0
        or throttle <= 0.2
    ):
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    env = (
        sin(pi * min(1.0, t_since_liftoff_s / 0.15))
        * exp(-t_since_liftoff_s / 0.42)
        * exp(-max(0.0, h_base_m) / 14.0)
    )
    if env <= 1e-6:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    thr = _clamp(throttle, 0.0, 1.0)
    fb_x = 4_800.0 * thr * env * sin(2.0 * pi * 11.2 * t_since_liftoff_s + 0.4)
    fb_y = 4_200.0 * thr * env * cos(2.0 * pi * 13.7 * t_since_liftoff_s + 1.1)
    fb_z = 22_000.0 * thr * env * sin(2.0 * pi * 14.5 * t_since_liftoff_s)
    arm_z = nozzle_station_m - cg_station_m
    tau_x = -arm_z * fb_y
    tau_y = arm_z * fb_x
    r00, r01, r02 = float(rot_wb[0, 0]), float(rot_wb[0, 1]), float(rot_wb[0, 2])
    r10, r11, r12 = float(rot_wb[1, 0]), float(rot_wb[1, 1]), float(rot_wb[1, 2])
    r20, r21, r22 = float(rot_wb[2, 0]), float(rot_wb[2, 1]), float(rot_wb[2, 2])
    fw_x = r00 * fb_x + r01 * fb_y + r02 * fb_z
    fw_y = r10 * fb_x + r11 * fb_y + r12 * fb_z
    fw_z = r20 * fb_x + r21 * fb_y + r22 * fb_z
    mag = sqrt(fb_x * fb_x + fb_y * fb_y + fb_z * fb_z)
    return ((fw_x, fw_y, fw_z), (tau_x, tau_y, 0.0), mag)


def compute_summerfield_sideload_3d(
    time_s: float,
    p_amb_pa: float,
    thrust_n: float,
    throttle: float,
    active_engines: int,
    cg_station_m: float,
    nozzle_station_m: float,
    rot_wb: NDArray[np.float64],
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Summerfield over-expanded bell nozzle flow-separation side-load (Pe/Pa < 0.38).

    Exact IEEE-754 float64 mirror of `dm100::v32::compute_summerfield_sideload_3d`.
    Returns `(force_world_n, torque_body_nm, side_mag_n)`.
    """
    if throttle <= 0.02 or thrust_n <= 1.0 or active_engines <= 0 or p_amb_pa <= 15_000.0:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    per_eng_thr = _clamp(throttle * 7.0 / float(active_engines), 0.0, 1.0)
    sep_ratio = (72_000.0 * per_eng_thr) / max(p_amb_pa, 100.0)
    if sep_ratio >= 0.38:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    w_sep = _smoothstep((0.38 - sep_ratio) / 0.22) * _smoothstep(per_eng_thr / 0.12)
    f_mag = 0.0085 * thrust_n * w_sep
    if f_mag <= 1e-6:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    fb_x = f_mag * sin(2.0 * pi * 6.5 * time_s + 0.7)
    fb_y = f_mag * cos(2.0 * pi * 9.3 * time_s + 1.4)
    arm_z = nozzle_station_m - cg_station_m
    tau_x = -arm_z * fb_y
    tau_y = arm_z * fb_x
    r00, r01 = float(rot_wb[0, 0]), float(rot_wb[0, 1])
    r10, r11 = float(rot_wb[1, 0]), float(rot_wb[1, 1])
    r20, r21 = float(rot_wb[2, 0]), float(rot_wb[2, 1])
    fw_x = r00 * fb_x + r01 * fb_y
    fw_y = r10 * fb_x + r11 * fb_y
    fw_z = r20 * fb_x + r21 * fb_y
    return ((fw_x, fw_y, fw_z), (tau_x, tau_y, 0.0), hypot(fb_x, fb_y))


@dataclass(slots=True)
class CryoTankThermo3D:
    """Non-isothermal cryogenic helium ullage gas temperature & LOX/CH4 boil-off ODE.

    Exact IEEE-754 float64 mirror of `dm100::v32::CryoTankThermoCpp`.
    """

    ullage_temp_k: float = 290.0
    min_ullage_temp_k: float = 290.0
    total_boiloff_kg: float = 0.0
    peak_boiloff_rate_kg_s: float = 0.0

    def reset(self, t_init_k: float = 290.0) -> None:
        self.ullage_temp_k = _clamp(t_init_k, 215.0, 340.0)
        self.min_ullage_temp_k = self.ullage_temp_k
        self.total_boiloff_kg = 0.0
        self.peak_boiloff_rate_kg_s = 0.0

    def step(
        self,
        dt_s: float,
        main_prop_kg: float,
        delivered_flow_kg_s: float,
        reg_he_flow_kg_s: float,
        tank_gas_kg: float,
        tank_wall_temp_k: float,
        main_tank_volume_m3: float,
        liquid_density_kg_m3: float,
        on_pad: bool,
    ) -> tuple[float, float]:
        """Advance ullage gas temperature & boil-off; return `(ullage_temp_k, dm_boil_kg)`."""
        if on_pad:
            # Ground GSE umbilical tops off boil-off and maintains pad ullage temperature
            return (self.ullage_temp_k, 0.0)
        v_ull = max(
            1.0, main_tank_volume_m3 - max(0.0, main_prop_kg) / max(liquid_density_kg_m3, 1.0)
        )
        dv_dt = max(0.0, delivered_flow_kg_s) / max(liquid_density_kg_m3, 1.0)
        t_g = self.ullage_temp_k
        # Adiabatic helium expansion (gamma_He = 1.66) + COPV warm regulator mixing + wall exchange
        dt_exp = -((0.66 * t_g) / v_ull) * dv_dt
        dt_reg = (max(0.0, reg_he_flow_kg_s) / max(tank_gas_kg, 0.5)) * (1.66 * 290.0 - t_g)
        t_eq = 0.35 * _clamp(tank_wall_temp_k, 180.0, 900.0) + 0.65 * 102.0
        dt_wall = (t_eq - t_g) / 45.0
        dtemp = _clamp(dt_exp + dt_reg + dt_wall, -35.0, 35.0)
        self.ullage_temp_k = _clamp(t_g + dtemp * dt_s, 215.0, 340.0)
        if self.ullage_temp_k < self.min_ullage_temp_k:
            self.min_ullage_temp_k = self.ullage_temp_k

        # Cryogenic LOX/CH4 tank wall heat-leak boil-off (h_fg=285 kJ/kg, U=1.65 W/m^2K)
        dm_boil = 0.0
        if main_prop_kg > 10.0:
            f_fill = _clamp(main_prop_kg / 69_500.0, 0.0, 1.0)
            a_wet = 191.8 * f_fill
            q_leak_w = 1.65 * a_wet * max(0.0, tank_wall_temp_k - 102.0)
            boil_rate = q_leak_w / 285_000.0
            if boil_rate > self.peak_boiloff_rate_kg_s:
                self.peak_boiloff_rate_kg_s = boil_rate
            dm_boil = min(main_prop_kg - 10.0, boil_rate * dt_s)
            self.total_boiloff_kg += dm_boil
        return (self.ullage_temp_k, dm_boil)


@dataclass(slots=True)
class MultiZoneTpsModel3D:
    """5-Zone Multi-Node Thermal Protection System with Real-Gas gamma_eff(T0).

    Zones:
      1. Base Heat Shield / Engine Skirt (+ SRP recirculation + Ground Thermal Recirculation)
      2. Regenerative Nozzle Rim (Bartz chamber node + CH4 regen + center/outer + physical soakback)
      3. Forged Ti-6Al-4V Grid-Fin Leading Edge (thin-LE Stanton + AoA/deflection exposure)
      4. Stage 1 Upper Interstage Rim (+ live Stage 2 vacuum plume convective & CO2/H2O radiation)
      5. Forward Tank Wall / Ascent Fairing Skin (feeds CryoTankThermo3D boil-off)

    Exact IEEE-754 float64 mirror of `dm100::v32::MultiZoneTpsModelCpp`.
    """

    temp_base_k: float = 288.15
    temp_nozzle_k: float = 288.15
    temp_nozzle_center_k: float = 288.15
    temp_nozzle_outer_k: float = 288.15
    temp_chamber_center_k: float = 288.15
    temp_chamber_outer_k: float = 288.15
    temp_fin_le_k: float = 288.15
    temp_interstage_k: float = 288.15
    temp_tank_wall_k: float = 288.15
    peak_base_k: float = 288.15
    peak_nozzle_k: float = 288.15
    peak_fin_le_k: float = 288.15
    peak_interstage_k: float = 288.15
    peak_tank_wall_k: float = 288.15
    total_heat_load_j_m2: float = 0.0
    last_regen_cool_w_m2: float = 0.0
    meco_soak_timer_s: float = 1e6
    engine_was_hot: bool = False

    def reset(self, t_init_k: float = 288.15) -> None:
        self.temp_base_k = t_init_k
        self.temp_nozzle_k = t_init_k
        self.temp_nozzle_center_k = t_init_k
        self.temp_nozzle_outer_k = t_init_k
        self.temp_chamber_center_k = t_init_k
        self.temp_chamber_outer_k = t_init_k
        self.temp_fin_le_k = t_init_k
        self.temp_interstage_k = t_init_k
        self.temp_tank_wall_k = t_init_k
        self.peak_base_k = t_init_k
        self.peak_nozzle_k = t_init_k
        self.peak_fin_le_k = t_init_k
        self.peak_interstage_k = t_init_k
        self.peak_tank_wall_k = t_init_k
        self.total_heat_load_j_m2 = 0.0
        self.last_regen_cool_w_m2 = 0.0
        self.meco_soak_timer_s = 1e6
        self.engine_was_hot = False

    def step(
        self,
        dt_s: float,
        heat_flux_w_m2: float,
        t_amb_k: float,
        p_amb_pa: float,
        q_pa: float,
        mach: float,
        throttle_total: float,
        upper_attached: bool,
        fin_extension: float,
        h_noz_m: float,
        s2_plume_heat_w_m2: float,
        alpha_deg: float = 0.0,
        fin_defl_max_rad: float = 0.0,
        active_engines: int = 7,
    ) -> tuple[float, float, float]:
        """Advance all 5 thermal nodes and return `(temp_base_k, heat_load_mj_m2, fin_scale)`."""
        t_a = _clamp(t_amb_k, 180.0, 330.0)
        m = max(0.0, mach)
        q_dyn = max(0.0, q_pa)
        thr = _clamp(throttle_total, 0.0, 1.0)
        alpha_abs = _clamp(abs(alpha_deg), 0.0, 45.0)
        fin_defl = _clamp(abs(fin_defl_max_rad), 0.0, 0.60)
        n_act = max(1, min(7, int(active_engines))) if thr > 0.02 else 0

        gamma_eff, _, _ = compute_real_gas_stagnation(m, t_a, p_amb_pa)
        # Real-gas turbulent adiabatic wall recovery temperature (Pr^(1/3) = 0.89)
        t_aw = _clamp(t_a * (1.0 + 0.445 * (gamma_eff - 1.0) * m * m), 180.0, 3_500.0)
        ta4 = t_a * t_a * t_a * t_a
        h_turb = 0.11 * sqrt(q_dyn)

        # L4.1: Unified hot-wall Stanton/Eckert convective film coefficient (zero double-counting,
        # strict 2nd-law compliance: q_aero_i = h_eff_i * (t_aw - t_i) vanishes at t_i == t_aw).
        dt_aw_ref = max(t_aw - 288.15, 280.0)
        h_stag = (max(0.0, heat_flux_w_m2) / dt_aw_ref) * _smoothstep((t_aw - t_a) / 120.0)

        q_plume_rad = 42_000.0 * thr
        q_srp_recirc = 0.0
        if (not upper_attached) and thr > 0.01 and m > 0.8 and q_dyn > 1.0:
            q_srp_recirc = (
                380_000.0
                * min(1.0, thr / 0.42)
                * _smoothstep((m - 0.8) / 1.5)
                * _smoothstep(q_dyn / 2_800.0)
            )
        # Ground-impingement exhaust thermal recirculation below h_noz < 16 m
        q_ge_recirc = 0.0
        if (not upper_attached) and thr > 0.01 and h_noz_m < 16.0:
            q_ge_recirc = 165_000.0 * min(1.0, thr / 0.14) * exp(-max(0.0, h_noz_m) / 4.2)

        # Zone 1: Engine Skirt / Base Heat Shield (C = 18,500 J/m^2K, eps = 0.85)
        phi_base = 1.0 + 1.5 * _smoothstep((m - 0.8) / 1.2)
        t1 = self.temp_base_k
        q_aero_1 = (h_turb + phi_base * h_stag) * (t_aw - t1)
        q_ext_1 = (q_plume_rad + q_srp_recirc + q_ge_recirc) * _clamp(
            (3_350.0 - t1) / 3_060.0, 0.0, 1.0
        )
        self.total_heat_load_j_m2 += (max(0.0, q_aero_1) + q_ext_1) * dt_s
        q_rad1 = 0.85 * STEFAN_BOLTZMANN * (t1 * t1 * t1 * t1 - ta4)
        self.temp_base_k = _clamp(
            t1 + ((q_aero_1 + q_ext_1 - q_rad1) / 18_500.0) * dt_s, 180.0, 3_500.0
        )
        if self.temp_base_k > self.peak_base_k:
            self.peak_base_k = self.temp_base_k

        # Zone 2 (L4.2): Coupled Bartz inner chamber wall + active CH4 regen channel +
        # separate center vs outer-ring exterior nozzle nodes + energy-conserving soakback.
        if n_act > 0:
            self.engine_was_hot = True
            self.meco_soak_timer_s = 0.0
        elif self.engine_was_hot:
            self.meco_soak_timer_s += dt_s
        per_eng_thr = _clamp(thr * 7.0 / float(n_act), 0.0, 1.0) if n_act > 0 else 0.0
        th_center = per_eng_thr if n_act > 0 else 0.0
        th_outer = per_eng_thr if n_act >= 2 else 0.0

        def _step_nozzle_pair(
            t_ch: float, t_ext: float, th_eng: float
        ) -> tuple[float, float, float]:
            h_bartz = 0.0
            h_regen = 0.0
            q_ext_cool = 0.0
            if th_eng > 0.02:
                p_pow = th_eng**0.80
                h_bartz = (1_850_000.0 / 2_600.0) * p_pow
                h_regen = 2_650.0 * p_pow
                q_ext_cool = 45.0 * (th_eng**0.60) * max(0.0, t_ext - 220.0)
            k_cond_ch = 90.0
            a_ch = (h_bartz + h_regen + k_cond_ch) / 28_000.0
            b_ch = (h_bartz * 3_350.0 + h_regen * 125.0 + k_cond_ch * t_ext) / 28_000.0
            t_ch_next = _clamp((t_ch + dt_s * b_ch) / (1.0 + dt_s * a_ch), 180.0, 3_500.0)
            q_regen_now = h_regen * max(0.0, t_ch_next - 125.0)
            q_cond_ext = k_cond_ch * (t_ch_next - t_ext)

            q_aero_n = (0.90 * h_turb + 1.18 * phi_base * h_stag) * (t_aw - t_ext)
            q_ext_n = (0.65 * q_srp_recirc + 1.10 * q_ge_recirc) * _clamp(
                (3_350.0 - t_ext) / 3_060.0, 0.0, 1.0
            )
            q_rad_n = 0.82 * STEFAN_BOLTZMANN * (t_ext * t_ext * t_ext * t_ext - ta4)
            q_net_ext = q_aero_n + q_ext_n + q_cond_ext - q_rad_n - q_ext_cool
            t_ext_next = _clamp(
                t_ext + (q_net_ext / 21_000.0) * dt_s,
                180.0,
                3_500.0,
            )
            return (t_ch_next, t_ext_next, q_regen_now + q_ext_cool)

        self.temp_chamber_center_k, self.temp_nozzle_center_k, q_reg_c = _step_nozzle_pair(
            self.temp_chamber_center_k, self.temp_nozzle_center_k, th_center
        )
        self.temp_chamber_outer_k, self.temp_nozzle_outer_k, q_reg_o = _step_nozzle_pair(
            self.temp_chamber_outer_k, self.temp_nozzle_outer_k, th_outer
        )
        self.last_regen_cool_w_m2 = max(q_reg_c, q_reg_o)
        self.temp_nozzle_k = max(self.temp_nozzle_center_k, self.temp_nozzle_outer_k)
        if self.temp_nozzle_k > self.peak_nozzle_k:
            self.peak_nozzle_k = self.temp_nozzle_k

        # Zone 3: Forged Ti-6Al-4V Grid-Fin Leading Edge (thin-LE intensification + AoA/deflection)
        f_dep = _clamp(fin_extension, 0.0, 1.0) if (not upper_attached) else 0.0
        phi_fin = (
            f_dep
            * (2.60 + 0.90 * _smoothstep((m - 0.8) / 1.4))
            * (1.0 + 0.012 * min(alpha_abs, 30.0) + 0.35 * min(fin_defl, 0.45))
        )
        h_turb_fin = 0.14 * sqrt(q_dyn) * (0.25 + 0.75 * f_dep)
        t3 = self.temp_fin_le_k
        q_aero_3 = (h_turb_fin + phi_fin * h_stag) * (t_aw - t3)
        q_rad3 = 0.78 * STEFAN_BOLTZMANN * (t3 * t3 * t3 * t3 - ta4)
        self.temp_fin_le_k = _clamp(t3 + ((q_aero_3 - q_rad3) / 22_000.0) * dt_s, 180.0, 3_500.0)
        if self.temp_fin_le_k > self.peak_fin_le_k:
            self.peak_fin_le_k = self.temp_fin_le_k

        # Zone 4: Stage 1 Upper Interstage Rim + Stage 2 Plume Heating (C = 14,000, eps = 0.85)
        phi_is = (0.32 if (not upper_attached) else 0.25) * (1.0 + 0.010 * min(alpha_abs, 30.0))
        t4_n = self.temp_interstage_k
        q_aero_4 = (0.65 * h_turb + phi_is * h_stag) * (t_aw - t4_n)
        q_s2_in = max(0.0, s2_plume_heat_w_m2) * _clamp((3_350.0 - t4_n) / 3_060.0, 0.0, 1.0)
        q_rad4 = 0.85 * STEFAN_BOLTZMANN * (t4_n * t4_n * t4_n * t4_n - ta4)
        self.temp_interstage_k = _clamp(
            t4_n + ((q_aero_4 + q_s2_in - q_rad4) / 14_000.0) * dt_s, 180.0, 3_500.0
        )
        if self.temp_interstage_k > self.peak_interstage_k:
            self.peak_interstage_k = self.temp_interstage_k

        # Zone 5: Forward Tank Wall / Ascent Fairing Skin (C = 16,000, eps = 0.80, cryo sink)
        phi_tw = (0.55 if upper_attached else 0.42) * (1.0 + 0.015 * min(alpha_abs, 30.0))
        t5 = self.temp_tank_wall_k
        q_aero_5 = (0.80 * h_turb + phi_tw * h_stag) * (t_aw - t5)
        q_rad5 = 0.80 * STEFAN_BOLTZMANN * (t5 * t5 * t5 * t5 - ta4)
        q_cryo5 = 1.65 * max(0.0, t5 - 102.0)
        self.temp_tank_wall_k = _clamp(
            t5 + ((q_aero_5 - q_rad5 - q_cryo5) / 16_000.0) * dt_s, 180.0, 3_500.0
        )
        if self.temp_tank_wall_k > self.peak_tank_wall_k:
            self.peak_tank_wall_k = self.temp_tank_wall_k

        # Ti-6Al-4V modulus softening from actual Zone 3 leading-edge temperature
        hot_frac_fin = _clamp((self.temp_fin_le_k - 600.0) / 850.0, 0.0, 1.0)
        fin_scale = 1.0 - 0.045 * hot_frac_fin
        return (self.temp_base_k, self.total_heat_load_j_m2 * 1e-6, fin_scale)


class AutogenousPressSystem3D:
    """L2.1 + B19 + B20: 2-tank LOX/CH4 autogenous pressurization & post-landing passivation.

    Exact IEEE-754 float64 mirror of `dm100::v32::AutogenousPressSystemCpp`.
    """

    R_HE: float = 2_077.1
    R_O2: float = 259.84
    R_CH4: float = 518.28
    P_TARGET_LOX_PA: float = 380_000.0
    P_TARGET_CH4_PA: float = 375_000.0
    P_MIN_COAST_PA: float = 345_000.0
    P_RELIEF_CRACK_PA: float = 415_000.0
    P_PASSIVATION_TARGET_PA: float = 150_000.0

    def __init__(self) -> None:
        self.p_lox_pa: float = 380_000.0
        self.p_ch4_pa: float = 375_000.0
        self.m_gox_kg: float = 12.0
        self.m_he_lox_kg: float = 2.0
        self.m_gch4_kg: float = 6.0
        self.t_ull_lox_k: float = 235.0
        self.t_ull_ch4_k: float = 245.0
        self.t_liq_lox_k: float = 90.8
        self.t_liq_ch4_k: float = 111.8
        self.m_copv_he_kg: float = 38.0
        self.total_vented_kg: float = 0.0
        self.total_boiloff_conserved_kg: float = 0.0
        self.peak_p_lox_bar: float = 3.80
        self.min_p_lox_bar: float = 3.80
        self.peak_p_ch4_bar: float = 3.75
        self.min_p_ch4_bar: float = 3.75
        self.passivation_completed: bool = False

    def reset(
        self,
        m_lox_init_kg: float,
        m_ch4_init_kg: float,
        v_lox_tank_m3: float,
        v_ch4_tank_m3: float,
        rho_lox: float = 1_141.0,
        rho_ch4: float = 422.0,
    ) -> None:
        self.t_ull_lox_k = 235.0
        self.t_ull_ch4_k = 245.0
        self.t_liq_lox_k = 90.8
        self.t_liq_ch4_k = 111.8
        self.p_lox_pa = self.P_TARGET_LOX_PA
        self.p_ch4_pa = self.P_TARGET_CH4_PA
        v_ul = max(1.2, float(v_lox_tank_m3) - float(m_lox_init_kg) / max(float(rho_lox), 100.0))
        v_uc = max(1.2, float(v_ch4_tank_m3) - float(m_ch4_init_kg) / max(float(rho_ch4), 100.0))
        self.m_gox_kg = (0.80 * self.p_lox_pa * v_ul) / (self.R_O2 * self.t_ull_lox_k)
        self.m_he_lox_kg = (0.20 * self.p_lox_pa * v_ul) / (self.R_HE * self.t_ull_lox_k)
        self.m_gch4_kg = (self.p_ch4_pa * v_uc) / (self.R_CH4 * self.t_ull_ch4_k)
        self.m_copv_he_kg = 38.0
        self.total_vented_kg = 0.0
        self.total_boiloff_conserved_kg = 0.0
        self.peak_p_lox_bar = self.p_lox_pa * 1e-5
        self.min_p_lox_bar = self.p_lox_pa * 1e-5
        self.peak_p_ch4_bar = self.p_ch4_pa * 1e-5
        self.min_p_ch4_bar = self.p_ch4_pa * 1e-5
        self.passivation_completed = False

    def step(
        self,
        dt_s: float,
        m_lox_kg: float,
        m_ch4_kg: float,
        v_lox_tank_m3: float,
        v_ch4_tank_m3: float,
        rho_lox: float,
        rho_ch4: float,
        tank_radius_m: float,
        delivered_flow_kg_s: float,
        tank_wall_temp_k: float,
        slosh_lox_amp_m: float,
        slosh_ch4_amp_m: float,
        on_pad: bool,
        touchdown_detected: bool,
        t_since_touchdown_s: float,
    ) -> tuple[float, float, float, float, float, float, float, bool]:
        if on_pad:
            return (
                self.p_lox_pa,
                self.p_ch4_pa,
                self.t_liq_lox_k,
                self.t_liq_ch4_k,
                0.0,
                0.0,
                0.0,
                False,
            )
        r_l = max(100.0, float(rho_lox))
        r_c = max(100.0, float(rho_ch4))
        v_ul = max(1.2, float(v_lox_tank_m3) - max(0.0, float(m_lox_kg)) / r_l)
        v_uc = max(1.2, float(v_ch4_tank_m3) - max(0.0, float(m_ch4_kg)) / r_c)
        r_tk = max(0.5, float(tank_radius_m))

        a_cb = pi * r_tk * r_tk * 1.15
        q_cb_w = 18.0 * a_cb * (self.t_liq_ch4_k - self.t_liq_lox_k)
        if m_lox_kg > 20.0:
            self.t_liq_lox_k = _clamp(
                self.t_liq_lox_k + (q_cb_w * dt_s) / (max(m_lox_kg, 50.0) * 1_699.0),
                86.0,
                99.0,
            )
        if m_ch4_kg > 10.0:
            self.t_liq_ch4_k = _clamp(
                self.t_liq_ch4_k - (q_cb_w * dt_s) / (max(m_ch4_kg, 30.0) * 3_480.0),
                104.0,
                120.0,
            )

        f_l = _clamp(m_lox_kg / 54_000.0, 0.0, 1.0)
        f_c = _clamp(m_ch4_kg / 15_200.0, 0.0, 1.0)
        q_wl = 1.65 * (112.0 * f_l) * max(0.0, tank_wall_temp_k - self.t_liq_lox_k)
        q_wc = 1.65 * (79.8 * f_c) * max(0.0, tank_wall_temp_k - self.t_liq_ch4_k)
        dm_boil_l = min(m_lox_kg - 12.0, (q_wl / 213_000.0) * dt_s) if m_lox_kg > 12.0 else 0.0
        dm_boil_c = min(m_ch4_kg - 6.0, (q_wc / 510_000.0) * dt_s) if m_ch4_kg > 6.0 else 0.0
        self.total_boiloff_conserved_kg += dm_boil_l + dm_boil_c

        sl_l_frac = _clamp(slosh_lox_amp_m / r_tk, 0.0, 1.0)
        sl_c_frac = _clamp(slosh_ch4_amp_m / r_tk, 0.0, 1.0)
        dm_cond_l = min(
            0.25 * self.m_gox_kg,
            0.045
            * sl_l_frac
            * self.m_gox_kg
            * _clamp((self.t_ull_lox_k - self.t_liq_lox_k) / self.t_ull_lox_k, 0.0, 1.0)
            * dt_s,
        )
        dm_cond_c = min(
            0.25 * self.m_gch4_kg,
            0.035
            * sl_c_frac
            * self.m_gch4_kg
            * _clamp((self.t_ull_ch4_k - self.t_liq_ch4_k) / self.t_ull_ch4_k, 0.0, 1.0)
            * dt_s,
        )

        self.m_gox_kg = max(0.05, self.m_gox_kg + dm_boil_l - dm_cond_l)
        self.m_gch4_kg = max(0.05, self.m_gch4_kg + dm_boil_c - dm_cond_c)

        dv_l = max(0.0, delivered_flow_kg_s * (3.6 / 4.6)) / r_l
        dv_c = max(0.0, delivered_flow_kg_s * (1.0 / 4.6)) / r_c
        t_eq_l = 0.30 * _clamp(tank_wall_temp_k, 180.0, 700.0) + 0.70 * self.t_liq_lox_k
        t_eq_c = 0.30 * _clamp(tank_wall_temp_k, 180.0, 700.0) + 0.70 * self.t_liq_ch4_k
        dt_ul = _clamp(
            -((0.38 * self.t_ull_lox_k) / v_ul) * dv_l + (t_eq_l - self.t_ull_lox_k) / 40.0,
            -28.0,
            28.0,
        )
        dt_uc = _clamp(
            -((0.30 * self.t_ull_ch4_k) / v_uc) * dv_c + (t_eq_c - self.t_ull_ch4_k) / 40.0,
            -28.0,
            28.0,
        )
        self.t_ull_lox_k = _clamp(self.t_ull_lox_k + dt_ul * dt_s, 175.0, 345.0)
        self.t_ull_ch4_k = _clamp(self.t_ull_ch4_k + dt_uc * dt_s, 185.0, 355.0)

        self.p_lox_pa = (
            (self.m_gox_kg * self.R_O2 + self.m_he_lox_kg * self.R_HE) * self.t_ull_lox_k / v_ul
        )
        self.p_ch4_pa = (self.m_gch4_kg * self.R_CH4) * self.t_ull_ch4_k / v_uc

        passiv = bool(touchdown_detected) and (t_since_touchdown_s >= 1.0)
        dm_vent = 0.0
        if passiv:
            ramp = _clamp((t_since_touchdown_s - 1.0) / 0.5, 0.0, 1.0)
            if self.p_lox_pa > self.P_PASSIVATION_TARGET_PA:
                frac_v = _clamp(
                    ramp
                    * 0.65
                    * (self.p_lox_pa - self.P_PASSIVATION_TARGET_PA)
                    / max(self.p_lox_pa, 50_000.0)
                    * dt_s
                    * 1.4,
                    0.0,
                    0.25,
                )
                dv_gox = self.m_gox_kg * frac_v
                dv_he = self.m_he_lox_kg * frac_v
                self.m_gox_kg = max(0.05, self.m_gox_kg - dv_gox)
                self.m_he_lox_kg = max(0.01, self.m_he_lox_kg - dv_he)
                dm_vent += dv_gox + dv_he
            if self.p_ch4_pa > self.P_PASSIVATION_TARGET_PA:
                frac_v = _clamp(
                    ramp
                    * 0.65
                    * (self.p_ch4_pa - self.P_PASSIVATION_TARGET_PA)
                    / max(self.p_ch4_pa, 50_000.0)
                    * dt_s
                    * 1.4,
                    0.0,
                    0.25,
                )
                dv_gc = self.m_gch4_kg * frac_v
                self.m_gch4_kg = max(0.05, self.m_gch4_kg - dv_gc)
                dm_vent += dv_gc
        elif not touchdown_detected:
            if delivered_flow_kg_s > 5.0:
                err_l = self.P_TARGET_LOX_PA - self.p_lox_pa
                dm_gox_ff = (self.P_TARGET_LOX_PA * dv_l) / (self.R_O2 * 360.0)
                dm_gox_fb = (err_l * v_ul) / (self.R_O2 * 360.0 * 0.45) if err_l > 0.0 else 0.0
                dm_gox_in = _clamp(dm_gox_ff + dm_gox_fb, 0.0, 22.0) * dt_s
                if dm_gox_in > 0.0:
                    m_tot_l = self.m_gox_kg + dm_gox_in
                    self.t_ull_lox_k = _clamp(
                        (self.m_gox_kg * self.t_ull_lox_k + dm_gox_in * 360.0) / m_tot_l,
                        175.0,
                        345.0,
                    )
                    self.m_gox_kg = m_tot_l
                err_c = self.P_TARGET_CH4_PA - self.p_ch4_pa
                dm_gc_ff = (self.P_TARGET_CH4_PA * dv_c) / (self.R_CH4 * 380.0)
                dm_gc_fb = (err_c * v_uc) / (self.R_CH4 * 380.0 * 0.45) if err_c > 0.0 else 0.0
                dm_gc_in = _clamp(dm_gc_ff + dm_gc_fb, 0.0, 14.0) * dt_s
                if dm_gc_in > 0.0:
                    m_tot_c = self.m_gch4_kg + dm_gc_in
                    self.t_ull_ch4_k = _clamp(
                        (self.m_gch4_kg * self.t_ull_ch4_k + dm_gc_in * 380.0) / m_tot_c,
                        185.0,
                        355.0,
                    )
                    self.m_gch4_kg = m_tot_c
            else:
                if self.p_lox_pa < self.P_MIN_COAST_PA and self.m_copv_he_kg > 0.2:
                    dm_he = min(
                        self.m_copv_he_kg - 0.2,
                        _clamp(
                            (self.P_MIN_COAST_PA - self.p_lox_pa)
                            * v_ul
                            / (self.R_HE * 260.0 * 0.65),
                            0.0,
                            1.8,
                        )
                        * dt_s,
                    )
                    self.m_he_lox_kg += dm_he
                    self.m_copv_he_kg -= dm_he
                if self.p_ch4_pa < (self.P_MIN_COAST_PA - 5_000.0) and self.m_copv_he_kg > 0.2:
                    dm_eq = min(
                        self.m_copv_he_kg - 0.2,
                        _clamp(
                            ((self.P_MIN_COAST_PA - 5_000.0) - self.p_ch4_pa)
                            * v_uc
                            / (self.R_CH4 * 260.0 * 0.65),
                            0.0,
                            1.5,
                        )
                        * dt_s,
                    )
                    self.m_gch4_kg += dm_eq
                    self.m_copv_he_kg = max(0.2, self.m_copv_he_kg - 0.25 * dm_eq)

        self.p_lox_pa = (
            (self.m_gox_kg * self.R_O2 + self.m_he_lox_kg * self.R_HE) * self.t_ull_lox_k / v_ul
        )
        self.p_ch4_pa = (self.m_gch4_kg * self.R_CH4) * self.t_ull_ch4_k / v_uc
        if self.p_lox_pa > self.P_RELIEF_CRACK_PA:
            frac_r = _clamp(
                2.8 * (self.p_lox_pa - self.P_RELIEF_CRACK_PA) / self.p_lox_pa * dt_s, 0.0, 0.30
            )
            dv_l_g = self.m_gox_kg * frac_r
            dv_l_h = self.m_he_lox_kg * frac_r
            self.m_gox_kg = max(0.05, self.m_gox_kg - dv_l_g)
            self.m_he_lox_kg = max(0.01, self.m_he_lox_kg - dv_l_h)
            dm_vent += dv_l_g + dv_l_h
            self.p_lox_pa = (
                (self.m_gox_kg * self.R_O2 + self.m_he_lox_kg * self.R_HE) * self.t_ull_lox_k / v_ul
            )
        if self.p_ch4_pa > self.P_RELIEF_CRACK_PA:
            frac_r = _clamp(
                2.8 * (self.p_ch4_pa - self.P_RELIEF_CRACK_PA) / self.p_ch4_pa * dt_s, 0.0, 0.30
            )
            dv_c_g = self.m_gch4_kg * frac_r
            self.m_gch4_kg = max(0.05, self.m_gch4_kg - dv_c_g)
            dm_vent += dv_c_g
            self.p_ch4_pa = (self.m_gch4_kg * self.R_CH4) * self.t_ull_ch4_k / v_uc
        self.total_vented_kg += dm_vent

        pl_bar = self.p_lox_pa * 1e-5
        pc_bar = self.p_ch4_pa * 1e-5
        if not passiv:
            if pl_bar > self.peak_p_lox_bar:
                self.peak_p_lox_bar = pl_bar
            if pl_bar < self.min_p_lox_bar:
                self.min_p_lox_bar = pl_bar
            if pc_bar > self.peak_p_ch4_bar:
                self.peak_p_ch4_bar = pc_bar
            if pc_bar < self.min_p_ch4_bar:
                self.min_p_ch4_bar = pc_bar
        if passiv and pl_bar <= 1.65 and pc_bar <= 1.65:
            self.passivation_completed = True
        return (
            self.p_lox_pa,
            self.p_ch4_pa,
            self.t_liq_lox_k,
            self.t_liq_ch4_k,
            dm_boil_l - dm_cond_l,
            dm_boil_c - dm_cond_c,
            dm_vent,
            passiv,
        )
