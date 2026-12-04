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

    bank_max_xy_nm: float = 45_000.0
    bank_max_z_nm: float = 12_000.0
    roll_low_bank_nm: float = 1_500.0
    deadband_xy_nm: float = 280.0
    deadband_z_nm: float = 80.0
    valve_tau_s: float = 0.025
    valve_nm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    peak_xy_nm: float = 0.0
    peak_z_nm: float = 0.0
    peak_landing_xy_nm: float = 0.0
    pulse_count: int = 0

    def reset(
        self,
        bank_max_xy_nm: float = 45_000.0,
        bank_max_z_nm: float = 12_000.0,
    ) -> None:
        self.bank_max_xy_nm = max(1_000.0, bank_max_xy_nm)
        self.bank_max_z_nm = max(500.0, bank_max_z_nm)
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
        """Advance solenoid valves and return realized body-frame RCS torque [N*m]."""
        alpha_v = 1.0 - exp(-dt_s / max(self.valve_tau_s, 1e-4))
        for i in range(3):
            b_max = self.bank_max_xy_nm if i < 2 else self.bank_max_z_nm
            db = self.deadband_xy_nm if i < 2 else self.deadband_z_nm
            k_on = 0
            if rcs_prop_kg <= 0.0:
                v_cmd = 0.0
            else:
                u = _clamp(float(cmd_nm[i]), -b_max, b_max)
                au = abs(u)
                if au < db:
                    v_cmd = 0.0
                else:
                    b_act = (
                        b_max
                        if (i < 2 or au > self.roll_low_bank_nm)
                        else self.roll_low_bank_nm
                    )
                    duty = _clamp(au / b_act, 0.0, 1.0)
                    k_on = int(floor(duty * 10.0 + 0.5))
                    sgn = 1.0 if u >= 0.0 else -1.0
                    if n_sub >= 4:
                        slot = int(floor((float(sub_i) * 10.0) / float(n_sub)))
                        v_cmd = (sgn * b_act) if (slot < k_on) else 0.0
                    else:
                        v_cmd = sgn * b_act * (float(k_on) / 10.0)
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
