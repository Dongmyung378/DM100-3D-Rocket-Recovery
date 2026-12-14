"""15-State Multiplicative EKF (MEKF) and causal actuator/torque-bias estimator.

Error state vector (15-DOF):
  dx = [dp(3), dv(3), dtheta(3), db_a(3), db_g(3)]^T

Strictly causal: consumes ONLY `TelemetryPacket3D`, forecast atmosphere/wind, and past
issued `ActuatorCommand3D`. Never receives hidden true wind gusts, scale errors, or true biases.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import acos, cos, degrees, exp, hypot, radians, sin, sqrt, tan

import numpy as np
from numpy.typing import NDArray

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import (
    R_AIR,
    DM100VehicleConfig,
    GncV2Config,
    MassProperties3D,
    mass_properties_3d,
)
from dm100_3d.coords import (
    axis_angle_to_quat_wxyz,
    normalize_quat_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
    quat_to_rotmat,
)
from dm100_3d.gnc.notch_filter import StructuralFilter3D
from dm100_3d.interfaces import ActuatorCommand3D, TelemetryPacket3D
from dm100_3d.physics import (
    ENGINE_NOZZLE_XY_M,
    AtmosphereLUT,
    Wind3DLUT,
    compute_coriolis_and_centrifugal_3d,
    compute_engine_thrust_3d,
    compute_forces_and_torques_3d,
    srp_nominal_cp_shift_m,
    srp_nominal_drag_multiplier,
    wgs84_coriolis_and_transport_enu,
    wgs84_normal_gravity,
)
from dm100_3d.physics.atmosphere_3d import fast_gravity


def _skew(v: NDArray[np.float64]) -> NDArray[np.float64]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class SensorConfig3D:
    """Sensor noise, bias, and dropout envelope for 6DOF telemetry."""

    position_noise_m: float = 0.0
    velocity_noise_m_s: float = 0.0
    attitude_noise_deg: float = 0.0
    gyro_noise_deg_s: float = 0.0
    accel_noise_m_s2: float = 0.0
    gyro_bias_deg_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_bias_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dropout_rate: float = 0.0
    observation_delay_steps: int = 0
    action_delay_steps: int = 0


@dataclass(frozen=True, slots=True)
class EstimatedState3D:
    time_s: float
    pos_enu_m: tuple[float, float, float]
    vel_enu_m_s: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    omega_body_rad_s: tuple[float, float, float]
    accel_bias_world_m_s2: tuple[float, float, float]
    gyro_bias_body_rad_s: tuple[float, float, float]
    torque_bias_body_nm: tuple[float, float, float]
    main_propellant_kg: float
    rcs_propellant_kg: float
    gear_extension: float
    fin_deflection_rad: tuple[float, float, float, float]
    fin_extension: float
    gimbal_rad: tuple[float, float]
    engine_throttle: float
    upper_attached: bool
    on_pad: bool
    touchdown_detected: bool
    active_engines: int
    restarts_used: int
    gps_blackout: bool = False
    radar_foot_height_m: float | None = None


class CausalEstimator3D:
    """15-State MEKF + causal latency propagator + 3-axis external torque-bias estimator."""

    def __init__(
        self,
        *,
        vehicle: DM100VehicleConfig,
        forecast_atmo: AtmosphereLUT,
        forecast_wind: Wind3DLUT,
        latitude_deg: float = 37.0,
        coriolis_enabled: bool = True,
        planar_coriolis_only: bool = False,
        sensor_config: SensorConfig3D | None = None,
        control_dt_s: float = 0.02,
        gnc_v2: GncV2Config | None = None,
    ) -> None:
        self.vehicle = vehicle
        self.forecast_atmo = forecast_atmo
        self.forecast_wind = forecast_wind
        self.latitude_deg = float(latitude_deg)
        self.coriolis_enabled = bool(coriolis_enabled)
        self.planar_coriolis_only = bool(planar_coriolis_only)
        self.sensor_config = sensor_config or SensorConfig3D()
        self.control_dt_s = float(control_dt_s)
        self.gnc_v2 = gnc_v2 or GncV2Config()

        # Nominal MEKF state
        self.initialized: bool = False
        self.last_meas_t: float = 0.0
        self.p: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self.v: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self.q: NDArray[np.float64] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.b_a: NDArray[np.float64] = np.zeros(3, dtype=np.float64)  # ENU accel residual bias
        self.b_g: NDArray[np.float64] = np.zeros(3, dtype=np.float64)  # body gyro bias
        self.P: NDArray[np.float64] = np.diag(
            [1.0] * 3 + [0.5] * 3 + [1e-3] * 3 + [0.5] * 3 + [1e-5] * 3
        )

        # Measurement noise floors
        sc = self.sensor_config
        sig_p = max(sc.position_noise_m, 0.05)
        sig_v = max(sc.velocity_noise_m_s, 0.03)
        sig_att = max(radians(sc.attitude_noise_deg), radians(0.015))
        self.R_meas = np.diag([sig_p**2] * 3 + [sig_v**2] * 3 + [sig_att**2] * 3)
        self.H_meas = np.zeros((9, 15), dtype=np.float64)
        self.H_meas[0:3, 0:3] = np.eye(3)
        self.H_meas[3:6, 3:6] = np.eye(3)
        self.H_meas[6:9, 6:9] = np.eye(3)

        self.command_history: deque[tuple[float, ActuatorCommand3D]] = deque(maxlen=64)
        self.torque_bias_body_nm: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._last_omega_filt: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._prev_ang_sample: tuple | None = None
        self._sep_time_s: float | None = None

        # DM100 3D v2 (M2) Strapdown INS + Single-Path Elliptic CSI Filter + Matched DOB state
        self._a_dist_world: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._csi_omega_filter: StructuralFilter3D | None = (
            StructuralFilter3D(upper_attached=True) if self.gnc_v2.use_structural_filter else None
        )
        if self._csi_omega_filter is not None and self.vehicle.use_v60_core_physics:
            self._csi_omega_filter.enable_mass_scheduled(
                float(self.vehicle.propellant.main_propellant_kg),
                1.0 / max(self.control_dt_s, 1e-4),
            )
        self._csi_dob_torque_filter: StructuralFilter3D | None = (
            self._csi_omega_filter.clone() if self._csi_omega_filter is not None else None
        )
        self._gps_outage_s: float = 0.0
        self._in_gps_blackout: bool = False
        self._gps_reacq_buf: deque[tuple[NDArray[np.float64], NDArray[np.float64]]] = deque(
            maxlen=3
        )
        self._gps_reacq_start_s: float | None = None
        self._radar_foot_height_m: float | None = None
        # v2.3.0 causal ASDS barge datalink latch for moving-deck radar plane fusion
        self._has_deck_state: bool = False
        self._last_deck_t: float = 0.0
        self._last_deck_p: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._last_deck_v: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._last_deck_q: NDArray[np.float64] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._last_deck_om: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        # v3.2.0 Integrated Causal Sensor FDIR state (strictly gated on gnc_v2.use_sensor_fdir)
        self.sensor_fdir_radar_fault: bool = False
        self._radar_stuck_count: int = 0
        self._radar_raim_count: int = 0
        self._has_prev_radar_range: bool = False
        self._prev_radar_range_m: float = 0.0
        self.sensor_fdir_gyro_fault: bool = False
        self._gyro_fault_channel: int = -1
        self._gyro_disagree_count: list[int] = [0, 0, 0]
        self.sensor_fdir_pyro_isolated: bool = False
        self._pyro_isolated_ticks: int = 0
        self._prev_upper_attached: bool = True
        self._sep_detect_time_s: float = -1e9
        self._last_clean_accel_b: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._last_clean_omega_b: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self.sensor_fdir_plume_mitigated: bool = False
        self._plume_mitigated_ticks: int = 0
        # v6.5.0 L10.3 Hardened Sensor FDIR (CUSUM gyro, 2-ch parity, accel AR, radar clamp iso)
        self._gyro_fault_channel2: int = -1
        self._gyro_2ch_disagree_count: int = 0
        self._gyro_cusum: list[float] = [0.0, 0.0, 0.0]
        self.sensor_fdir_cusum_gyro: bool = False
        self.sensor_fdir_gyro_2ch: bool = False
        self._accel_anom_count: int = 0
        self.sensor_fdir_accel_anomaly: bool = False
        self._radar_clamp_consec: int = 0
        self.sensor_fdir_radar_clamp_isolated: bool = False
        self.sensor_health_mask: int = 0
        # v6.5.0 L8.3/L8.4 NIS monitor, 2-state Mass/Thrust-Scale KF, 4-band Wind/Rho & Momentum DOB
        self.last_gps_nis: float = 0.0
        self.last_st_nis: float = 0.0
        self.gps_chi2_rejects: int = 0
        self.st_chi2_rejects: int = 0
        self._has_m_kf: bool = False
        self._m_kf_kg: float = 0.0
        self._p_m_kf: float = 400.0
        self._thrust_scale_kf: float = 1.0
        self._wind_est_xy_4: list[list[float]] = [[0.0, 0.0] for _ in range(4)]
        self._rho_scale_est: float = 1.0
        self._has_mom_dob: bool = False
        self._l_hat_body: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._prev_dob_tau: tuple[float, float, float] = (0.16, 0.16, 0.22)
        self._H_gps = np.zeros((6, 15), dtype=np.float64)
        self._H_gps[0:3, 0:3] = np.eye(3)
        self._H_gps[3:6, 3:6] = np.eye(3)
        self._R_gps = np.diag([sig_p**2] * 3 + [sig_v**2] * 3)
        self._H_att = np.zeros((3, 15), dtype=np.float64)
        self._H_att[0:3, 6:9] = np.eye(3)
        self._R_att_pad = np.diag([sig_att**2] * 3)
        self._R_att_st = np.diag([radians(0.025) ** 2] * 3)
        if self.gnc_v2.use_strapdown_mekf:
            self.P = np.diag(
                [0.25] * 3
                + [0.05] * 3
                + [radians(0.10) ** 2] * 3
                + [0.08**2] * 3
                + [radians(0.03) ** 2] * 3
            )

    def record_command(self, time_s: float, cmd: ActuatorCommand3D) -> None:
        exec_end = time_s + (self.sensor_config.action_delay_steps + 1) * self.control_dt_s
        self.command_history.append((exec_end, cmd))

    def _nominal_mass(self, pkt: TelemetryPacket3D) -> float:
        return (
            self.vehicle.booster_dry_mass_kg
            + max(pkt.main_propellant_kg, 0.0)
            + max(pkt.rcs_propellant_kg, 0.0)
            + (self.vehicle.upper_stage.total_mass_kg if pkt.upper_attached else 0.0)
        )

    def _mass_props(
        self, mass: float, gear_ext: float, upper_attached: bool, rcs_kg: float
    ) -> MassProperties3D:
        if self.gnc_v2.use_dual_tank_mass_props:
            return mass_properties_3d(
                mass,
                gear_ext,
                vehicle=self.vehicle,
                upper_attached=upper_attached,
                dual_tank=True,
                rcs_propellant_kg=rcs_kg,
                dual_tank_geom=self.gnc_v2.dual_tank_geometry,
            )
        return mass_properties_3d(
            mass, gear_ext, vehicle=self.vehicle, upper_attached=upper_attached
        )

    def _nominal_srp_terms(
        self,
        altitude_m: float,
        vel_enu_m_s: NDArray[np.float64],
        q_wxyz: NDArray[np.float64],
        throttle: float,
        upper_attached: bool,
        time_s: float,
    ) -> tuple[float, float]:
        """Causal nominal SRP (drag_multiplier, cp_shift_m) for MEKF propagation & torque bias."""
        if (not self.gnc_v2.use_srp_iip_feedforward) or upper_attached or throttle <= 1e-6:
            return 1.0, 0.0
        t_k, p_pa, rho = self.forecast_atmo.at(altitude_m)
        wx, wy, wz = self.forecast_wind.at(altitude_m, time_s)
        v_rel = np.array(
            [float(vel_enu_m_s[0]) - wx, float(vel_enu_m_s[1]) - wy, float(vel_enu_m_s[2]) - wz],
            dtype=np.float64,
        )
        spd = float(np.linalg.norm(v_rel))
        if spd <= 1.0:
            return 1.0, 0.0
        q_pa = 0.5 * rho * spd * spd
        mach = spd / sqrt(1.4 * R_AIR * t_k)
        vz_b = float((quat_to_rotmat(q_wxyz).T @ v_rel)[2])
        t_nom, _ = compute_engine_thrust_3d(throttle, p_pa, self.vehicle)
        r_body = self.vehicle.geometry.body_radius_m
        drag_mult = srp_nominal_drag_multiplier(
            mach=mach,
            v_air_zb_m_s=vz_b,
            thrust_n=t_nom,
            dynamic_pressure_pa=q_pa,
            body_radius_m=r_body,
            eta_nom=self.gnc_v2.srp_nominal_eta,
            upper_attached=False,
        )
        cp_shift = srp_nominal_cp_shift_m(
            mach=mach,
            v_air_zb_m_s=vz_b,
            thrust_n=t_nom,
            dynamic_pressure_pa=q_pa,
            body_radius_m=r_body,
            upper_attached=False,
        )
        return drag_mult, cp_shift

    def _nominal_transonic_cp_shift_m(
        self,
        altitude_m: float,
        vel_enu_m_s: NDArray[np.float64],
        upper_attached: bool,
        time_s: float,
    ) -> float:
        if not self.gnc_v2.use_v65_smooth_gnc:
            return 0.0
        t_k, _, _ = self.forecast_atmo.at(altitude_m)
        wx, wy, wz = self.forecast_wind.at(altitude_m, time_s)
        v_rel = np.array(
            [float(vel_enu_m_s[0]) - wx, float(vel_enu_m_s[1]) - wy, float(vel_enu_m_s[2]) - wz],
            dtype=np.float64,
        )
        spd = float(np.linalg.norm(v_rel))
        if spd <= 1.0:
            return 0.0
        mach = spd / sqrt(1.4 * R_AIR * max(t_k, 150.0))
        if mach < 0.65 or mach > 1.65:
            return 0.0
        dm = (mach - 1.02) / 0.14
        return (-1.0 if upper_attached else 0.55) * 0.85 * exp(-(dm * dm))

    def _nominal_world_accel(
        self, pkt: TelemetryPacket3D, q_wxyz: NDArray[np.float64], omega_b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        mass = self._nominal_mass(pkt)
        mp = self._mass_props(mass, pkt.gear_extension, pkt.upper_attached, pkt.rcs_propellant_kg)
        thr_cl = max(0.0, min(1.0, pkt.engine_throttle))
        srp_drag_mult, srp_cp_shift = self._nominal_srp_terms(
            float(self.p[2]),
            self.v,
            q_wxyz,
            thr_cl,
            pkt.upper_attached,
            pkt.measurement_time_s,
        )
        tr_cp = self._nominal_transonic_cp_shift_m(
            float(self.p[2]), self.v, pkt.upper_attached, pkt.measurement_time_s
        )
        ft = compute_forces_and_torques_3d(
            altitude_m=float(self.p[2]),
            vel_enu_m_s=self.v,
            quat_wxyz=q_wxyz,
            omega_body_rad_s=omega_b,
            cg_station_m=mp.cg_station_m,
            throttle_actual=thr_cl,
            gimbal_rad=pkt.gimbal_rad,
            rcs_torque_body_nm=(0.0, 0.0, 0.0),
            fin_deflection_rad=pkt.fin_deflection_rad,
            fin_extension=pkt.fin_extension,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=pkt.measurement_time_s,
            vehicle=self.vehicle,
            upper_attached=pkt.upper_attached,
            axial_drag_multiplier=srp_drag_mult,
            cp_shift_m=srp_cp_shift + tr_cp,
        )
        if self.gnc_v2.use_wgs84_gravity:
            g_loc = wgs84_normal_gravity(self.latitude_deg, float(self.p[2]))
            a_cor = wgs84_coriolis_and_transport_enu(
                altitude_m=float(self.p[2]),
                vel_enu_m_s=self.v,
                latitude_deg=self.latitude_deg,
                coriolis_enabled=self.coriolis_enabled,
                planar_coriolis_only=self.planar_coriolis_only,
            )
        else:
            g_loc = fast_gravity(float(self.p[2]))
            a_cor = compute_coriolis_and_centrifugal_3d(
                altitude_m=float(self.p[2]),
                vel_enu_m_s=self.v,
                latitude_deg=self.latitude_deg,
                coriolis_enabled=self.coriolis_enabled,
                planar_coriolis_only=self.planar_coriolis_only,
            )
        if pkt.on_pad and pkt.upper_attached and ft.force_world_n[2] < mass * g_loc:
            return np.zeros(3, dtype=np.float64)
        a_w = np.asarray(ft.force_world_n, dtype=np.float64) / mass + a_cor
        a_w[2] -= g_loc
        return a_w

    def _predict_actuators(
        self, pkt: TelemetryPacket3D
    ) -> tuple[tuple[float, float], float, tuple[float, float, float, float]]:
        gim = [float(pkt.gimbal_rad[0]), float(pkt.gimbal_rad[1])]
        thr = float(pkt.engine_throttle)
        fins = [float(v) for v in pkt.fin_deflection_rad]
        begin = pkt.measurement_time_s
        g_tau = self.vehicle.propulsion.gimbal_tau_s
        e_tau = self.vehicle.propulsion.nominal_engine_tau_s
        f_tau = self.vehicle.fins.actuator_time_constant_s

        for end, cmd in self.command_history:
            if end <= begin + 1e-12:
                continue
            dur = min(end, pkt.time_s) - begin
            if dur <= 0.0:
                continue
            if (not self.gnc_v2.use_strapdown_mekf) or (pkt.engine_throttle >= 1e-3):
                thr = cmd.throttle_cmd + (thr - cmd.throttle_cmd) * exp(-dur / e_tau)
            for i in range(2):
                gim[i] = cmd.gimbal_rad[i] + (gim[i] - cmd.gimbal_rad[i]) * exp(-dur / g_tau)
            for i in range(4):
                fins[i] = cmd.fin_deflection_rad[i] + (fins[i] - cmd.fin_deflection_rad[i]) * exp(
                    -dur / f_tau
                )
            begin += dur
        return (
            (gim[0], gim[1]),
            max(0.0, min(1.0, thr)),
            (fins[0], fins[1], fins[2], fins[3]),
        )

    def _joseph_update(
        self,
        h_mat: NDArray[np.float64],
        r_mat: NDArray[np.float64],
        y_innov: NDArray[np.float64],
        *,
        gain_scale: float = 1.0,
        ba_clip: float = 0.45,
        mask_roll_schmidt: bool = False,
        chi2_gate: float = 0.0,
    ) -> tuple[float, bool]:
        """Apply Joseph-stabilized MEKF measurement update with optional gain ramp & chi^2 gate."""
        s_mat = h_mat @ self.P @ h_mat.T + r_mat
        s_inv = np.linalg.inv(s_mat)
        nis = float(y_innov @ s_inv @ y_innov)
        rejected = bool(chi2_gate > 0.0 and nis > 4.0 * chi2_gate)
        cpp = get_cpp_backend()
        if cpp is not None:
            self.p, self.v, self.q, self.b_a, self.b_g, self.P = cpp.mekf_joseph_update(
                self.p,
                self.v,
                self.q,
                self.b_a,
                self.b_g,
                self.P,
                np.ascontiguousarray(h_mat, dtype=np.float64),
                np.ascontiguousarray(r_mat, dtype=np.float64),
                np.ascontiguousarray(y_innov, dtype=np.float64),
                float(gain_scale),
                float(ba_clip),
                bool(mask_roll_schmidt),
                float(chi2_gate),
            )
            return nis, rejected
        if rejected:
            return nis, True
        eff_gain = float(gain_scale)
        if chi2_gate > 0.0 and nis > chi2_gate:
            eff_gain *= sqrt(chi2_gate / max(nis, 1e-12))
        k_gain = eff_gain * (self.P @ h_mat.T @ s_inv)
        if mask_roll_schmidt:
            k_gain[8, :] = 0.0
            k_gain[14, :] = 0.0
        dx = k_gain @ y_innov

        self.p += dx[0:3]
        self.v += dx[3:6]
        dth = dx[6:9]
        dq_inj = axis_angle_to_quat_wxyz(dth, float(np.linalg.norm(dth)))
        self.q = normalize_quat_wxyz(quat_multiply_wxyz(self.q, dq_inj), canonical=True)
        self.b_a = np.clip(self.b_a + dx[9:12], -ba_clip, ba_clip)
        self.b_g = np.clip(self.b_g + dx[12:15], -radians(0.5), radians(0.5))

        i_kh = np.eye(15, dtype=np.float64) - k_gain @ h_mat
        self.P = i_kh @ self.P @ i_kh.T + k_gain @ r_mat @ k_gain.T
        self.P = 0.5 * (self.P + self.P.T)
        return nis, False

    def _strapdown_world_accel(
        self, pkt: TelemetryPacket3D, q_wxyz: NDArray[np.float64], a_meas_b: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return `(a_world_net, r_wb, a_b_corr)` from Strapdown IMU specific force."""
        r_wb = quat_to_rotmat(q_wxyz)
        a_b_corr = a_meas_b - self.b_a
        if self.gnc_v2.use_wgs84_gravity:
            g_loc = wgs84_normal_gravity(self.latitude_deg, float(self.p[2]))
            a_cor = wgs84_coriolis_and_transport_enu(
                altitude_m=float(self.p[2]),
                vel_enu_m_s=self.v,
                latitude_deg=self.latitude_deg,
                coriolis_enabled=self.coriolis_enabled,
                planar_coriolis_only=self.planar_coriolis_only,
            )
        else:
            g_loc = fast_gravity(float(self.p[2]))
            a_cor = compute_coriolis_and_centrifugal_3d(
                altitude_m=float(self.p[2]),
                vel_enu_m_s=self.v,
                latitude_deg=self.latitude_deg,
                coriolis_enabled=self.coriolis_enabled,
                planar_coriolis_only=self.planar_coriolis_only,
            )
        if pkt.on_pad and pkt.upper_attached:
            return np.zeros(3, dtype=np.float64), r_wb, a_b_corr
        a_w = r_wb @ a_b_corr + a_cor
        a_w[2] -= g_loc
        return a_w, r_wb, a_b_corr

    def _observe_strapdown_v2(self, pkt: TelemetryPacket3D) -> EstimatedState3D:
        """15-State Strapdown INS MEKF v2 + Innovation 3-Fix GPS + Ray-Gated Slant Radar."""
        om_meas = np.asarray(pkt.omega_body_rad_s, dtype=np.float64).copy()
        a_meas = np.asarray(pkt.accel_body_m_s2, dtype=np.float64).copy()
        if self.gnc_v2.use_sensor_fdir:
            if pkt.has_tmr_imu:
                gs = (
                    np.asarray(pkt.omega_body_rad_s, dtype=np.float64),
                    np.asarray(pkt.gyro_ch2_body_rad_s, dtype=np.float64),
                    np.asarray(pkt.gyro_ch3_body_rad_s, dtype=np.float64),
                )
                if self._gyro_fault_channel >= 0:
                    if self.gnc_v2.use_v65_autonomy_fdir:
                        if self._gyro_fault_channel2 >= 0:
                            sole = max(
                                0, min(2, 3 - self._gyro_fault_channel - self._gyro_fault_channel2)
                            )
                            om_meas = gs[sole].copy()
                        else:
                            ca = 1 if self._gyro_fault_channel == 0 else 0
                            cb = 1 if self._gyro_fault_channel == 2 else 2
                            ga, gb = gs[ca], gs[cb]
                            d_ab = float(np.linalg.norm(ga - gb))
                            if d_ab > 0.012:
                                self._gyro_2ch_disagree_count += 1
                            else:
                                self._gyro_2ch_disagree_count = 0
                            if self._gyro_2ch_disagree_count >= 4:
                                da = float(np.linalg.norm(ga - self._last_clean_omega_b))
                                db = float(np.linalg.norm(gb - self._last_clean_omega_b))
                                bad_ch = ca if da > db else cb
                                good_ch = cb if bad_ch == ca else ca
                                self._gyro_fault_channel2 = bad_ch
                                self.sensor_fdir_gyro_2ch = True
                                self.sensor_health_mask |= (1 << 4) | (1 << bad_ch)
                                om_meas = gs[good_ch].copy()
                            else:
                                om_meas = 0.5 * (ga + gb)
                    elif self._gyro_fault_channel == 0:
                        om_meas = 0.5 * (gs[1] + gs[2])
                    elif self._gyro_fault_channel == 1:
                        om_meas = 0.5 * (gs[0] + gs[2])
                    else:
                        om_meas = 0.5 * (gs[0] + gs[1])
                else:
                    g0, g1, g2 = gs
                    d01 = float(np.linalg.norm(g0 - g1))
                    d12 = float(np.linalg.norm(g1 - g2))
                    d02 = float(np.linalg.norm(g0 - g2))
                    k_thresh = 0.007853981633974483  # 0.45 deg/s
                    if d01 > k_thresh and d02 > k_thresh and d12 <= k_thresh:
                        self._gyro_disagree_count[0] += 1
                        self._gyro_disagree_count[1] = 0
                        self._gyro_disagree_count[2] = 0
                    elif d01 > k_thresh and d12 > k_thresh and d02 <= k_thresh:
                        self._gyro_disagree_count[1] += 1
                        self._gyro_disagree_count[0] = 0
                        self._gyro_disagree_count[2] = 0
                    elif d02 > k_thresh and d12 > k_thresh and d01 <= k_thresh:
                        self._gyro_disagree_count[2] += 1
                        self._gyro_disagree_count[0] = 0
                        self._gyro_disagree_count[1] = 0
                    else:
                        self._gyro_disagree_count = [0, 0, 0]
                    for ch in range(3):
                        if self._gyro_disagree_count[ch] >= 4:
                            self._gyro_fault_channel = ch
                            self.sensor_fdir_gyro_fault = True
                            self.sensor_health_mask |= 1 << ch
                    if self.gnc_v2.use_v65_autonomy_fdir and self._gyro_fault_channel < 0:
                        exc = (
                            min(d01, d02) - d12,
                            min(d01, d12) - d02,
                            min(d02, d12) - d01,
                        )
                        k_drift = 0.0022
                        h_cusum = 0.035
                        for ch in range(3):
                            self._gyro_cusum[ch] = max(
                                0.0, self._gyro_cusum[ch] + exc[ch] - k_drift
                            )
                            if self._gyro_cusum[ch] >= h_cusum:
                                self._gyro_fault_channel = ch
                                self.sensor_fdir_gyro_fault = True
                                self.sensor_fdir_cusum_gyro = True
                                self.sensor_health_mask |= (1 << 3) | (1 << ch)
                                break
                    om_meas = np.array(
                        [max(min(g0[i], g1[i]), min(max(g0[i], g1[i]), g2[i])) for i in range(3)],
                        dtype=np.float64,
                    )
            if self._prev_upper_attached and (not pkt.upper_attached):
                self._sep_detect_time_s = pkt.measurement_time_s
            self._prev_upper_attached = pkt.upper_attached
            dt_sep = pkt.measurement_time_s - self._sep_detect_time_s
            if (
                self.initialized
                and 0.0 <= dt_sep <= 0.16
                and (float(np.linalg.norm(a_meas)) > 85.0 or float(np.linalg.norm(om_meas)) > 4.0)
            ):
                a_meas = self._last_clean_accel_b.copy()
                om_meas = self._last_clean_omega_b.copy()
                self.sensor_fdir_pyro_isolated = True
                self._pyro_isolated_ticks += 1
                self.sensor_health_mask |= 1 << 8
                if self.gnc_v2.use_v65_autonomy_fdir:
                    q_att_pyro = radians(0.25) ** 2
                    for idx in range(3, 6):
                        self.P[idx, idx] += 0.04
                    for idx in range(6, 9):
                        self.P[idx, idx] += q_att_pyro
            else:
                self._last_clean_accel_b = a_meas.copy()
                if not (
                    self.gnc_v2.use_v65_autonomy_fdir
                    and self._gyro_2ch_disagree_count > 0
                    and self._gyro_fault_channel2 < 0
                ):
                    self._last_clean_omega_b = om_meas.copy()
        gps_pos = pkt.gps_pos_enu_m if pkt.gps_pos_enu_m is not None else pkt.pos_enu_m
        gps_vel = pkt.gps_vel_enu_m_s if pkt.gps_vel_enu_m_s is not None else pkt.vel_enu_m_s
        p_meas = np.asarray(gps_pos, dtype=np.float64)
        v_meas = np.asarray(gps_vel, dtype=np.float64)

        if not self.initialized:
            self.p = p_meas.copy()
            self.v = v_meas.copy()
            self.q = normalize_quat_wxyz(pkt.quat_wxyz, canonical=True)
            self.last_meas_t = pkt.measurement_time_s
            self._last_omega_filt = om_meas.copy()
            if self._csi_omega_filter is not None:
                self._csi_omega_filter.reset(
                    (float(om_meas[0]), float(om_meas[1])), upper_attached=pkt.upper_attached
                )
            self.initialized = True
        else:
            dt = pkt.measurement_time_s - self.last_meas_t
            if dt > 1e-9:
                cpp = get_cpp_backend()
                if cpp is not None:
                    self.p, self.v, self.q, self.P = cpp.mekf_strapdown_propagate(
                        self.p,
                        self.v,
                        self.q,
                        self.b_a,
                        self.b_g,
                        self.P,
                        om_meas,
                        a_meas,
                        float(dt),
                        float(self.latitude_deg),
                        bool(self.coriolis_enabled),
                        bool(self.planar_coriolis_only),
                        bool(self.gnc_v2.use_wgs84_gravity),
                        bool(pkt.on_pad and pkt.upper_attached),
                        bool(pkt.gps_valid),
                        float(self.sensor_config.gyro_noise_deg_s),
                        bool(self.gnc_v2.use_block2_margin_hardening),
                        bool(self.gnc_v2.use_v65_smooth_gnc),
                    )
                    self.last_meas_t = pkt.measurement_time_s
                else:
                    om_corr = om_meas - self.b_g
                    a_w, r_wb, a_b_corr = self._strapdown_world_accel(pkt, self.q, a_meas)
                    r_wb_jac = r_wb
                    if self.gnc_v2.use_v65_smooth_gnc and (not (pkt.on_pad and pkt.upper_attached)):
                        half = 0.5 * dt
                        dq_half = axis_angle_to_quat_wxyz(
                            om_corr, float(np.linalg.norm(om_corr)) * half
                        )
                        q_mid = normalize_quat_wxyz(
                            quat_multiply_wxyz(self.q, dq_half), canonical=True
                        )
                        r_wb_jac = quat_to_rotmat(q_mid)
                        v_mid = self.v + a_w * half
                        z_mid = float(self.p[2]) + float(self.v[2]) * half
                        if self.gnc_v2.use_wgs84_gravity:
                            g_mid = wgs84_normal_gravity(self.latitude_deg, z_mid)
                            a_cor_m = wgs84_coriolis_and_transport_enu(
                                altitude_m=z_mid,
                                vel_enu_m_s=v_mid,
                                latitude_deg=self.latitude_deg,
                                coriolis_enabled=self.coriolis_enabled,
                                planar_coriolis_only=self.planar_coriolis_only,
                            )
                        else:
                            g_mid = fast_gravity(z_mid)
                            a_cor_m = compute_coriolis_and_centrifugal_3d(
                                altitude_m=z_mid,
                                vel_enu_m_s=v_mid,
                                latitude_deg=self.latitude_deg,
                                coriolis_enabled=self.coriolis_enabled,
                                planar_coriolis_only=self.planar_coriolis_only,
                            )
                        a_w_mid = r_wb_jac @ a_b_corr + a_cor_m
                        a_w_mid[2] -= g_mid
                        self.p = self.p + v_mid * dt
                        self.v = self.v + a_w_mid * dt
                    else:
                        self.p = self.p + self.v * dt + 0.5 * a_w * (dt * dt)
                        self.v = self.v + a_w * dt
                    dq = axis_angle_to_quat_wxyz(om_corr, float(np.linalg.norm(om_corr)) * dt)
                    self.q = normalize_quat_wxyz(quat_multiply_wxyz(self.q, dq), canonical=True)

                    # Exact 15x15 Strapdown INS error-state transition Jacobian
                    f_mat = np.eye(15, dtype=np.float64)
                    f_mat[0:3, 3:6] = np.eye(3) * dt
                    a_mag = float(np.linalg.norm(a_b_corr))
                    if not (pkt.on_pad and pkt.upper_attached):
                        if self.gnc_v2.use_v65_smooth_gnc and self.coriolis_enabled:
                            lat_r = radians(self.latitude_deg)
                            om_y = 7.2921150e-5 * cos(lat_r)
                            om_z = 0.0 if self.planar_coriolis_only else (7.2921150e-5 * sin(lat_r))
                            f_mat[3, 4] += 2.0 * om_z * dt
                            f_mat[3, 5] -= 2.0 * om_y * dt
                            f_mat[4, 3] -= 2.0 * om_z * dt
                            f_mat[5, 3] += 2.0 * om_y * dt
                        # Couple velocity->attitude only under >= 1.5 m/s^2 specific force;
                        # in zero-g vacuum coast attitude is unobservable from GPS velocity.
                        if a_mag >= 1.5:
                            if self.gnc_v2.use_block2_margin_hardening:
                                f_mat[3:6, 6:8] = (-r_wb_jac @ _skew(a_b_corr))[:, 0:2] * dt
                            else:
                                f_mat[3:6, 6:9] = -r_wb_jac @ _skew(a_b_corr) * dt
                        f_mat[3:6, 9:12] = -r_wb_jac * dt
                    f_mat[6:9, 6:9] = np.eye(3) - _skew(om_corr) * dt
                    f_mat[6:9, 12:15] = -np.eye(3) * dt

                    # Process noise (with velocity covariance inflation during GPS blackout)
                    if not pkt.gps_valid:
                        q_v = (0.08**2 + (0.0012 * a_mag) ** 2) * dt
                    else:
                        q_v = (0.04**2 + (0.0005 * a_mag) ** 2) * dt
                    q_g = (
                        max(radians(self.sensor_config.gyro_noise_deg_s), radians(0.015)) ** 2 * dt
                    )
                    q_proc = np.diag(
                        [1e-5 * dt] * 3 + [q_v] * 3 + [q_g] * 3 + [2e-5 * dt] * 3 + [2e-9 * dt] * 3
                    )
                    self.P = f_mat @ self.P @ f_mat.T + q_proc
                    self.P = 0.5 * (self.P + self.P.T)
                    self.last_meas_t = pkt.measurement_time_s

            # 1. GPS measurement update with Innovation 3-Fix Reacquisition Validator (CDR C3)
            if not pkt.packet_dropped:
                if (not pkt.gps_valid) or (pkt.gps_pos_enu_m is None and not pkt.gps_valid):
                    self._in_gps_blackout = True
                    self._gps_outage_s += max(dt, 0.0)
                    self._gps_reacq_buf.clear()
                else:
                    dp_inn = p_meas - self.p
                    dv_inn = v_meas - self.v
                    allow_gps_update = True
                    gain_scale = 1.0

                    if self._in_gps_blackout and self._gps_outage_s > 2.0:
                        # Require 3 mutually consistent MEKF innovations (works at 1,000-1,600 m/s!)
                        self._gps_reacq_buf.append((dp_inn.copy(), dv_inn.copy()))
                        if len(self._gps_reacq_buf) < 3:
                            allow_gps_update = False
                        else:
                            max_dp_diff = 0.0
                            max_dv_diff = 0.0
                            buf_list = list(self._gps_reacq_buf)
                            for i in range(3):
                                for j in range(i + 1, 3):
                                    max_dp_diff = max(
                                        max_dp_diff,
                                        float(np.linalg.norm(buf_list[i][0] - buf_list[j][0])),
                                    )
                                    max_dv_diff = max(
                                        max_dv_diff,
                                        float(np.linalg.norm(buf_list[i][1] - buf_list[j][1])),
                                    )
                            if max_dp_diff <= 5.0 and max_dv_diff <= 2.0:
                                self._in_gps_blackout = False
                                self._gps_outage_s = 0.0
                                self._gps_reacq_buf.clear()
                                self._gps_reacq_start_s = pkt.measurement_time_s
                                gain_scale = 0.015
                            else:
                                allow_gps_update = False
                    elif self._in_gps_blackout:
                        self._in_gps_blackout = False
                        self._gps_outage_s = 0.0

                    if self._gps_reacq_start_s is not None:
                        el_r = pkt.measurement_time_s - self._gps_reacq_start_s
                        if el_r < 4.0:
                            u_r = max(0.0, el_r / 4.0)
                            gain_scale = min(1.0, 0.015 + 0.985 * u_r * u_r)
                        else:
                            self._gps_reacq_start_s = None

                    if allow_gps_update:
                        dec_roll_gps = (
                            self.vehicle.use_v43_hoverslam_sep
                            and self.gnc_v2.use_block2_margin_hardening
                            and (not pkt.upper_attached)
                            and (
                                (not self.gnc_v2.use_asds_landing)
                                or self.vehicle.use_v50_full_thermo_tvc
                                or (pkt.engine_throttle > 0.01 and float(self.p[2]) < 2_500.0)
                            )
                        )
                        if dec_roll_gps and (not self.gnc_v2.use_v65_smooth_gnc):
                            for r_idx in (8, 14):
                                for c_idx in range(15):
                                    if c_idx not in (8, 14):
                                        self.P[r_idx, c_idx] = 0.0
                                        self.P[c_idx, r_idx] = 0.0
                        y_gps = np.concatenate([dp_inn, dv_inn])
                        gps_chi2 = (
                            22.46
                            if (
                                self.gnc_v2.use_v65_smooth_gnc
                                and (self._gps_reacq_start_s is None)
                                and (not pkt.on_pad)
                            )
                            else 0.0
                        )
                        g_nis, g_rej = self._joseph_update(
                            self._H_gps,
                            self._R_gps,
                            y_gps,
                            gain_scale=gain_scale,
                            ba_clip=0.45,
                            mask_roll_schmidt=bool(self.gnc_v2.use_v65_smooth_gnc and dec_roll_gps),
                            chi2_gate=gps_chi2,
                        )
                        if self.gnc_v2.use_v65_smooth_gnc:
                            self.last_gps_nis = g_nis
                            if g_rej:
                                self.gps_chi2_rejects += 1

                # 2. Strictly causal attitude update (launchpad or vacuum star tracker only)
                if pkt.attitude_valid:
                    q_pad = normalize_quat_wxyz(pkt.quat_wxyz, canonical=True)
                    dq_err = quat_multiply_wxyz(quat_conjugate_wxyz(self.q), q_pad)
                    if dq_err[0] < 0.0:
                        dq_err = -dq_err
                    self._joseph_update(
                        self._H_att, self._R_att_pad, 2.0 * dq_err[1:4], ba_clip=0.45
                    )
                elif pkt.star_tracker_valid and pkt.star_tracker_quat_wxyz is not None:
                    q_st = normalize_quat_wxyz(pkt.star_tracker_quat_wxyz, canonical=True)
                    dq_err = quat_multiply_wxyz(quat_conjugate_wxyz(self.q), q_st)
                    if dq_err[0] < 0.0:
                        dq_err = -dq_err
                    st_chi2 = 16.27 if self.gnc_v2.use_v65_smooth_gnc else 0.0
                    st_nis, st_rej = self._joseph_update(
                        self._H_att,
                        self._R_att_st,
                        2.0 * dq_err[1:4],
                        ba_clip=0.45,
                        chi2_gate=st_chi2,
                    )
                    if self.gnc_v2.use_v65_smooth_gnc:
                        self.last_st_nis = st_nis
                        if st_rej:
                            self.st_chi2_rejects += 1

                # 2b. Latch causal ASDS barge datalink packet when valid
                if pkt.deck_datalink_valid:
                    self._has_deck_state = True
                    self._last_deck_t = float(pkt.deck_datalink_time_s)
                    self._last_deck_p = np.asarray(pkt.deck_pos_enu_m, dtype=np.float64)
                    self._last_deck_v = np.asarray(pkt.deck_vel_enu_m_s, dtype=np.float64)
                    self._last_deck_q = normalize_quat_wxyz(pkt.deck_quat_wxyz, canonical=True)
                    self._last_deck_om = np.asarray(pkt.deck_omega_world_rad_s, dtype=np.float64)

                # 3. Base-mounted slant radar altimeter with ray-intersection gating (CDR C5/H2)
                self._radar_foot_height_m = None
                radar_fused_this_step = False
                if pkt.radar_alt_valid and (not pkt.upper_attached) and (not pkt.on_pad):
                    radar_allowed = True
                    if self.gnc_v2.use_sensor_fdir and (not pkt.touchdown_detected):
                        if self.sensor_fdir_radar_fault or (
                            self.gnc_v2.use_v65_autonomy_fdir
                            and self.sensor_fdir_radar_clamp_isolated
                        ):
                            radar_allowed = False
                        else:
                            if (
                                self._has_prev_radar_range
                                and abs(float(self.v[2])) > 2.0
                                and abs(float(pkt.radar_range_m) - self._prev_radar_range_m) < 1e-4
                            ):
                                self._radar_stuck_count += 1
                            else:
                                self._radar_stuck_count = 0
                            self._prev_radar_range_m = float(pkt.radar_range_m)
                            self._has_prev_radar_range = True
                            if self._radar_stuck_count >= 4:
                                self.sensor_fdir_radar_fault = True
                                self.sensor_health_mask |= 1 << 6
                                radar_allowed = False
                    if (
                        (not self.vehicle.use_v60_core_physics)
                        and (not radar_allowed)
                        and self.gnc_v2.use_sensor_fdir
                        and pkt.baro_alt_valid
                        and float(self.p[2]) < 500.0
                    ):
                        y_baro = float(pkt.baro_alt_m) - float(self.p[2])
                        r_baro = 4.0
                        h_baro = np.zeros((1, 15), dtype=np.float64)
                        h_baro[0, 2] = 1.0
                        s_baro = float(self.P[2, 2]) + r_baro
                        if abs(y_baro) <= 4.0 * sqrt(max(s_baro, 1e-9)):
                            self._joseph_update(
                                h_baro,
                                np.array([[r_baro]], dtype=np.float64),
                                np.array([y_baro], dtype=np.float64),
                                ba_clip=0.45,
                                mask_roll_schmidt=(
                                    self.gnc_v2.use_v65_smooth_gnc and (not pkt.upper_attached)
                                ),
                            )
                    if radar_allowed:
                        mass_r = self._nominal_mass(pkt)
                        mp_r = self._mass_props(
                            mass_r, pkt.gear_extension, False, pkt.rcs_propellant_kg
                        )
                        r_wb_r = quat_to_rotmat(self.q)
                        cos_th = max(-1.0, min(1.0, float(r_wb_r[2, 2])))
                        tilt_rad = acos(cos_th)
                        p_base_est = self.p - r_wb_r @ np.array([0.0, 0.0, mp_r.cg_station_m])
                        d_ray = -r_wb_r[:, 2]

                        if self.gnc_v2.use_asds_landing:
                            # ASDS moving-deck slant radar plane fusion (strictly causal datalink)
                            if self._has_deck_state:
                                dt_d = max(
                                    0.0, min(0.5, pkt.measurement_time_s - self._last_deck_t)
                                )
                                p_d_est = self._last_deck_p + self._last_deck_v * dt_d
                                om_d_norm = float(np.linalg.norm(self._last_deck_om))
                                if om_d_norm > 1e-12 and dt_d > 0.0:
                                    dq_d = axis_angle_to_quat_wxyz(
                                        self._last_deck_om, om_d_norm * dt_d
                                    )
                                    q_d_est = normalize_quat_wxyz(
                                        quat_multiply_wxyz(dq_d, self._last_deck_q), canonical=True
                                    )
                                else:
                                    q_d_est = self._last_deck_q
                                r_d_est = quat_to_rotmat(q_d_est)
                                n_deck = r_d_est[:, 2]
                                denom = float(n_deck @ d_ray)
                                if denom < -0.5:
                                    neg_denom = -denom
                                    self._radar_foot_height_m = pkt.radar_range_m * max(
                                        neg_denom, 0.5
                                    ) - (0.0 - self.vehicle.landing_gear.foot_station_m)
                                    dp_bd = p_base_est - p_d_est
                                    t_deck = float(n_deck @ dp_bd) / neg_denom
                                    if t_deck >= 0.0:
                                        p_hit = p_base_est + t_deck * d_ray
                                        p_loc = r_d_est.T @ (p_hit - p_d_est)
                                        # 2 m interior guard inside 45 m x 26 m half-deck
                                        if (
                                            abs(float(p_loc[0])) <= 43.0
                                            and abs(float(p_loc[1])) <= 24.0
                                            and (float(p_base_est[2]) - float(p_d_est[2])) < 300.0
                                            and degrees(tilt_rad) < 15.0
                                        ):
                                            y_rad = float(pkt.radar_range_m) - t_deck
                                            sig_th = max(
                                                radians(0.15),
                                                sqrt(max(float(self.P[6, 6] + self.P[7, 7]), 1e-8)),
                                            )
                                            term_t = max(t_deck, 0.0) * tan(tilt_rad) * sig_th
                                            term_t_eff = (
                                                0.15 * term_t
                                                if self.vehicle.use_v60_core_physics
                                                else term_t
                                            )
                                            r_rad = (
                                                0.10**2
                                                + term_t_eff * term_t_eff
                                                + 0.05**2
                                                + (0.25 * dt_d) ** 2
                                            )
                                            h_rad = np.zeros((1, 15), dtype=np.float64)
                                            h_rad[0, 0:3] = n_deck / neg_denom
                                            if self.vehicle.use_v60_core_physics:
                                                t_tot = max(t_deck, 0.0) + mp_r.cg_station_m
                                                n_dot_xb = float(n_deck @ r_wb_r[:, 0])
                                                n_dot_yb = float(n_deck @ r_wb_r[:, 1])
                                                h_rad[0, 6] = (t_tot / neg_denom) * n_dot_yb
                                                h_rad[0, 7] = -(t_tot / neg_denom) * n_dot_xb
                                                h_rad[0, 8] = 0.0
                                            y_rad_eff = y_rad
                                            allow_upd = True
                                            plume_hit = False
                                            if (
                                                self.vehicle.use_v60_core_physics
                                                and self.gnc_v2.use_sensor_fdir
                                                and (not pkt.touchdown_detected)
                                            ):
                                                h_est_base = float(n_deck @ dp_bd)
                                                if h_est_base < 12.0 and pkt.engine_throttle > 0.02:
                                                    u_pw = max(
                                                        0.0, min(1.0, (12.0 - h_est_base) / 8.0)
                                                    )
                                                    pw = u_pw * u_pw * (3.0 - 2.0 * u_pw)
                                                    r_rad += (0.55 * pw) ** 2
                                                    if abs(y_rad_eff) > 0.35:
                                                        y_rad_eff = max(-0.35, min(0.35, y_rad_eff))
                                                        self.sensor_fdir_plume_mitigated = True
                                                        self._plume_mitigated_ticks += 1
                                                        self.sensor_health_mask |= 1 << 9
                                                        self._radar_foot_height_m = None
                                                        plume_hit = True
                                                        if self.gnc_v2.use_v65_autonomy_fdir:
                                                            self._radar_clamp_consec += 1
                                                            if self._radar_clamp_consec > 5:
                                                                self.sensor_fdir_radar_clamp_isolated = (  # noqa: E501
                                                                    True
                                                                )
                                                                allow_upd = False
                                                                self.sensor_health_mask |= 1 << 7
                                                    elif self.gnc_v2.use_v65_autonomy_fdir:
                                                        self._radar_clamp_consec = 0
                                                    self._radar_raim_count = 0
                                                else:
                                                    s_chk = float(
                                                        (h_rad @ self.P @ h_rad.T)[0, 0] + r_rad
                                                    )
                                                    chi2 = (y_rad * y_rad) / max(s_chk, 1e-9)
                                                    if chi2 > 16.0:
                                                        self._radar_raim_count += 1
                                                        allow_upd = False
                                                        self._radar_foot_height_m = None
                                                        if self._radar_raim_count >= 3:
                                                            self.sensor_fdir_radar_fault = True
                                                            self.sensor_health_mask |= 1 << 6
                                                    else:
                                                        self._radar_raim_count = 0
                                            s_rad = float((h_rad @ self.P @ h_rad.T)[0, 0] + r_rad)
                                            if allow_upd and abs(y_rad_eff) <= 5.0 * sqrt(
                                                max(s_rad, 1e-9)
                                            ):
                                                self._joseph_update(
                                                    h_rad,
                                                    np.array([[r_rad]], dtype=np.float64),
                                                    np.array([y_rad_eff], dtype=np.float64),
                                                    ba_clip=0.45,
                                                    mask_roll_schmidt=(
                                                        self.gnc_v2.use_v65_smooth_gnc
                                                        and (not pkt.upper_attached)
                                                    ),
                                                )
                                                radar_fused_this_step = True
                                                if (
                                                    self.vehicle.use_v60_core_physics
                                                    and (not plume_hit)
                                                    and (not pkt.touchdown_detected)
                                                ):
                                                    dv_rr = self.v - self._last_deck_v
                                                    rr_pred = float(n_deck @ dv_rr) / neg_denom
                                                    if (
                                                        abs(float(pkt.radar_range_rate_m_s)) > 1e-6
                                                        or abs(rr_pred) < 0.5
                                                    ):
                                                        y_rr = (
                                                            float(pkt.radar_range_rate_m_s)
                                                            - rr_pred
                                                        )
                                                        term_rr = (
                                                            abs(rr_pred) * tan(tilt_rad) * sig_th
                                                        )
                                                        r_rr = (
                                                            0.25**2
                                                            + term_rr * term_rr
                                                            + (0.30 * dt_d) ** 2
                                                        )
                                                        h_rr = np.zeros((1, 15), dtype=np.float64)
                                                        h_rr[0, 3:6] = n_deck / neg_denom
                                                        s_rr = float(
                                                            (h_rr @ self.P @ h_rr.T)[0, 0] + r_rr
                                                        )
                                                        if abs(y_rr) <= 4.0 * sqrt(max(s_rr, 1e-9)):
                                                            self._joseph_update(
                                                                h_rr,
                                                                np.array(
                                                                    [[r_rr]], dtype=np.float64
                                                                ),
                                                                np.array([y_rr], dtype=np.float64),
                                                                ba_clip=0.45,
                                                                mask_roll_schmidt=(
                                                                    self.gnc_v2.use_v65_smooth_gnc
                                                                    and (not pkt.upper_attached)
                                                                ),
                                                            )
                            else:
                                self._radar_foot_height_m = pkt.radar_range_m * max(cos_th, 0.5) - (
                                    0.0 - self.vehicle.landing_gear.foot_station_m
                                )
                        else:
                            # Convert hull-base radar slant range (z_radar_b=0) to foot height
                            self._radar_foot_height_m = pkt.radar_range_m * max(cos_th, 0.5) - (
                                0.0 - self.vehicle.landing_gear.foot_station_m
                            )
                            # Ray-ground intersection radius estimate (z = 0 nominal plane)
                            if float(d_ray[2]) < -0.5:
                                t_hit = max(0.0, -float(p_base_est[2]) / float(d_ray[2]))
                                r_hit_est = hypot(
                                    float(p_base_est[0] + t_hit * d_ray[0]),
                                    float(p_base_est[1] + t_hit * d_ray[1]),
                                )
                                if (
                                    (r_hit_est <= 12.0 or r_hit_est >= 25.0)
                                    and float(self.p[2]) < 300.0
                                    and degrees(tilt_rad) < 15.0
                                ):
                                    inv_c = 1.0 / max(cos_th, 0.5)
                                    h_pred = (float(self.p[2]) - mp_r.cg_station_m * cos_th) * inv_c
                                    y_rad = float(pkt.radar_range_m) - h_pred
                                    sig_th = max(
                                        radians(0.15),
                                        sqrt(max(float(self.P[6, 6] + self.P[7, 7]), 1e-8)),
                                    )
                                    slope_var = (
                                        (r_hit_est * tan(radians(2.5))) ** 2
                                        if r_hit_est <= 15.0
                                        else 0.0
                                    )
                                    term_t = max(h_pred, 0.0) * tan(tilt_rad) * sig_th
                                    term_t_eff = (
                                        0.15 * term_t
                                        if self.vehicle.use_v60_core_physics
                                        else term_t
                                    )
                                    r_rad = 0.10**2 + term_t_eff * term_t_eff + slope_var
                                    h_rad = np.zeros((1, 15), dtype=np.float64)
                                    h_rad[0, 2] = inv_c
                                    if self.vehicle.use_v60_core_physics:
                                        t_tot = max(h_pred, 0.0) + mp_r.cg_station_m
                                        h_rad[0, 6] = (t_tot * inv_c) * float(r_wb_r[2, 1])
                                        h_rad[0, 7] = -(t_tot * inv_c) * float(r_wb_r[2, 0])
                                        h_rad[0, 8] = 0.0
                                    y_rad_eff = y_rad
                                    allow_upd = True
                                    plume_hit = False
                                    if self.gnc_v2.use_sensor_fdir and (not pkt.touchdown_detected):
                                        h_est_base = float(self.p[2]) - mp_r.cg_station_m * cos_th
                                        if h_est_base < 12.0 and pkt.engine_throttle > 0.02:
                                            u_pw = max(0.0, min(1.0, (12.0 - h_est_base) / 8.0))
                                            pw = u_pw * u_pw * (3.0 - 2.0 * u_pw)
                                            r_rad += (0.55 * pw) ** 2
                                            if abs(y_rad_eff) > 0.35:
                                                y_rad_eff = max(-0.35, min(0.35, y_rad_eff))
                                                self.sensor_fdir_plume_mitigated = True
                                                self._plume_mitigated_ticks += 1
                                                self.sensor_health_mask |= 1 << 9
                                                self._radar_foot_height_m = None
                                                plume_hit = True
                                                if self.gnc_v2.use_v65_autonomy_fdir:
                                                    self._radar_clamp_consec += 1
                                                    if self._radar_clamp_consec > 5:
                                                        self.sensor_fdir_radar_clamp_isolated = True
                                                        allow_upd = False
                                                        self.sensor_health_mask |= 1 << 7
                                            elif self.gnc_v2.use_v65_autonomy_fdir:
                                                self._radar_clamp_consec = 0
                                            self._radar_raim_count = 0
                                        else:
                                            s_chk = float((h_rad @ self.P @ h_rad.T)[0, 0] + r_rad)
                                            chi2 = (y_rad * y_rad) / max(s_chk, 1e-9)
                                            if chi2 > 16.0:
                                                self._radar_raim_count += 1
                                                allow_upd = False
                                                self._radar_foot_height_m = None
                                                if self._radar_raim_count >= 3:
                                                    self.sensor_fdir_radar_fault = True
                                                    self.sensor_health_mask |= 1 << 6
                                            else:
                                                self._radar_raim_count = 0
                                    s_rad = float((h_rad @ self.P @ h_rad.T)[0, 0] + r_rad)
                                    if allow_upd and abs(y_rad_eff) <= 5.0 * sqrt(max(s_rad, 1e-9)):
                                        self._joseph_update(
                                            h_rad,
                                            np.array([[r_rad]], dtype=np.float64),
                                            np.array([y_rad_eff], dtype=np.float64),
                                            ba_clip=0.45,
                                            mask_roll_schmidt=(
                                                self.gnc_v2.use_v65_smooth_gnc
                                                and (not pkt.upper_attached)
                                            ),
                                        )
                                        radar_fused_this_step = True
                                        if (
                                            self.vehicle.use_v60_core_physics
                                            and (not plume_hit)
                                            and (not pkt.touchdown_detected)
                                        ):
                                            rr_pred = float(self.v[2]) * inv_c
                                            if (
                                                abs(float(pkt.radar_range_rate_m_s)) > 1e-6
                                                or abs(rr_pred) < 0.5
                                            ):
                                                y_rr = float(pkt.radar_range_rate_m_s) - rr_pred
                                                term_rr = abs(rr_pred) * tan(tilt_rad) * sig_th
                                                r_rr = 0.20**2 + term_rr * term_rr
                                                h_rr = np.zeros((1, 15), dtype=np.float64)
                                                h_rr[0, 5] = inv_c
                                                s_rr = inv_c * inv_c * float(self.P[5, 5]) + r_rr
                                                if abs(y_rr) <= 4.0 * sqrt(max(s_rr, 1e-9)):
                                                    self._joseph_update(
                                                        h_rr,
                                                        np.array([[r_rr]], dtype=np.float64),
                                                        np.array([y_rr], dtype=np.float64),
                                                        ba_clip=0.45,
                                                        mask_roll_schmidt=(
                                                            self.gnc_v2.use_v65_smooth_gnc
                                                            and (not pkt.upper_attached)
                                                        ),
                                                    )

                # 3b. L8.1: Decoupled Barometric Altimeter Fusion (blackout z <= 30 km & radar loss)
                if (
                    self.vehicle.use_v60_core_physics
                    and pkt.baro_alt_valid
                    and (not pkt.on_pad)
                    and (not pkt.touchdown_detected)
                    and float(self.p[2]) <= 30_000.0
                    and (
                        (not pkt.gps_valid)
                        or (
                            (
                                self.sensor_fdir_radar_fault
                                or (
                                    self.gnc_v2.use_v65_autonomy_fdir
                                    and self.sensor_fdir_radar_clamp_isolated
                                )
                            )
                            and float(self.p[2]) < 500.0
                        )
                        or (
                            (not radar_fused_this_step)
                            and (not pkt.radar_alt_valid)
                            and float(self.p[2]) < 500.0
                        )
                    )
                ):
                    y_baro = float(pkt.baro_alt_m) - float(self.p[2])
                    sig_baro = 2.0 + 10.0 * max(0.0, min(1.0, float(self.p[2]) / 30_000.0))
                    r_baro = sig_baro * sig_baro
                    h_baro = np.zeros((1, 15), dtype=np.float64)
                    h_baro[0, 2] = 1.0
                    s_baro = float(self.P[2, 2]) + r_baro
                    if abs(y_baro) <= 4.0 * sqrt(max(s_baro, 1e-9)):
                        self._joseph_update(
                            h_baro,
                            np.array([[r_baro]], dtype=np.float64),
                            np.array([y_baro], dtype=np.float64),
                            ba_clip=0.45,
                            mask_roll_schmidt=(
                                self.gnc_v2.use_v65_smooth_gnc and (not pkt.upper_attached)
                            ),
                        )

            # 4. Separate causal world aerodynamic/thrust disturbance observer for GNC guidance
            if pkt.on_pad or pkt.touchdown_detected:
                self._a_dist_world[:] = 0.0
            elif dt > 1e-9:
                a_w_imu, _, _ = self._strapdown_world_accel(pkt, self.q, a_meas)
                a_w_nom = self._nominal_world_accel(pkt, self.q, om_meas - self.b_g)
                if self.gnc_v2.use_sensor_fdir and self.gnc_v2.use_v65_autonomy_fdir:
                    dt_sep_a = pkt.measurement_time_s - self._sep_detect_time_s
                    if dt_sep_a > 0.25 or dt_sep_a < 0.0:
                        a_res_nrm = float(np.linalg.norm(a_w_imu - a_w_nom))
                        if a_res_nrm > 16.0:
                            self._accel_anom_count += 1
                        else:
                            self._accel_anom_count = 0
                        if self._accel_anom_count >= 5:
                            self.sensor_fdir_accel_anomaly = True
                            self.sensor_health_mask |= 1 << 5
                            for idx in range(3, 6):
                                self.P[idx, idx] += 0.04 * dt
                raw_dist = np.clip(a_w_imu - a_w_nom, -4.5, 4.5)
                a_lpf = 1.0 - exp(-dt / 0.28)
                self._a_dist_world = np.clip(
                    self._a_dist_world + a_lpf * (raw_dist - self._a_dist_world), -4.5, 4.5
                )
                if self.gnc_v2.use_v65_smooth_gnc:
                    full_fl = self.vehicle.propulsion.sea_level_thrust_n / max(
                        self.vehicle.propulsion.sea_level_isp_s * 9.80665, 1.0
                    )
                    flow_nom = max(0.0, min(1.0, pkt.engine_throttle)) * full_fl
                    if not self._has_m_kf:
                        self._m_kf_kg = float(pkt.main_propellant_kg)
                        self._p_m_kf = 400.0
                        self._thrust_scale_kf = 1.0
                        self._has_m_kf = True
                    else:
                        self._m_kf_kg = max(
                            0.0, self._m_kf_kg - flow_nom * self._thrust_scale_kf * dt
                        )
                        self._p_m_kf += 16.0 * dt
                        k_m = self._p_m_kf / (self._p_m_kf + 25.0 * 25.0)
                        self._m_kf_kg = max(
                            max(0.0, pkt.main_propellant_kg - 120.0),
                            min(
                                pkt.main_propellant_kg + 120.0,
                                self._m_kf_kg + k_m * (pkt.main_propellant_kg - self._m_kf_kg),
                            ),
                        )
                        self._p_m_kf = (1.0 - k_m) * self._p_m_kf
                    _, p_e, rho_e = self.forecast_atmo.at(float(self.p[2]))
                    w_e = self.forecast_wind.at(float(self.p[2]), pkt.measurement_time_s)
                    v_rel_e = (
                        float(self.v[0]) - w_e[0],
                        float(self.v[1]) - w_e[1],
                        float(self.v[2]) - w_e[2],
                    )
                    spd_e = sqrt(
                        v_rel_e[0] * v_rel_e[0] + v_rel_e[1] * v_rel_e[1] + v_rel_e[2] * v_rel_e[2]
                    )
                    q_e = 0.5 * rho_e * spd_e * spd_e
                    if q_e < 250.0 and pkt.engine_throttle > 0.25:
                        m_tot_kf = (
                            self.vehicle.booster_dry_mass_kg
                            + max(self._m_kf_kg, 0.0)
                            + max(pkt.rcs_propellant_kg, 0.0)
                            + (
                                self.vehicle.upper_stage.total_mass_kg
                                if pkt.upper_attached
                                else 0.0
                            )
                        )
                        t_nom_e = pkt.engine_throttle * (
                            self.vehicle.propulsion.sea_level_thrust_n
                            + self.vehicle.propulsion.nozzle_exit_area_m2 * (101_325.0 - p_e)
                        )
                        a_pred_z = t_nom_e / max(m_tot_kf, 1.0)
                        if a_pred_z > 5.0:
                            meas_ratio = max(
                                0.90, min(1.10, (float(a_meas[2]) - float(self.b_a[2])) / a_pred_z)
                            )
                            a_ts = 1.0 - exp(-dt / 1.8)
                            self._thrust_scale_kf = max(
                                0.92,
                                min(
                                    1.08,
                                    self._thrust_scale_kf
                                    + a_ts * (meas_ratio - self._thrust_scale_kf),
                                ),
                            )
                    elif (
                        q_e > 1_500.0 and pkt.engine_throttle < 0.02 and float(self.p[2]) < 30_000.0
                    ):
                        pz_e = float(self.p[2])
                        band = (
                            0
                            if pz_e < 3_000.0
                            else (1 if pz_e < 8_000.0 else (2 if pz_e < 16_000.0 else 3))
                        )
                        a_w4 = 1.0 - exp(-dt / 1.5)
                        m_e = max(self._nominal_mass(pkt), 1.0)
                        s_ax = 3.14159265358979323846 * (self.vehicle.geometry.body_radius_m**2)
                        a_drag_nom = (q_e * self.vehicle.aerodynamics.axial_cd_descent * s_ax) / m_e
                        if a_drag_nom > 1.5 and float(self.v[2]) < -40.0:
                            r_meas = max(
                                0.75, min(1.30, 1.0 + float(self._a_dist_world[2]) / a_drag_nom)
                            )
                            self._rho_scale_est += a_w4 * (r_meas - self._rho_scale_est)
                            k_w = max(spd_e, 40.0) / max(2.0 * a_drag_nom, 3.0)
                            for ax_w in range(2):
                                raw_w = max(-35.0, min(35.0, float(self._a_dist_world[ax_w]) * k_w))
                                self._wind_est_xy_4[band][ax_w] = max(
                                    -35.0,
                                    min(
                                        35.0,
                                        self._wind_est_xy_4[band][ax_w]
                                        + a_w4 * (raw_w - self._wind_est_xy_4[band][ax_w]),
                                    ),
                                )

        # Single-path CSI filter on Pitch/Yaw (Roll bypassed, alpha_om = 1.0!)
        om_now = om_meas - self.b_g
        if self._csi_omega_filter is not None:
            om_out = self._csi_omega_filter.filter_sample(
                om_now,
                upper_attached=pkt.upper_attached,
                main_prop_kg=pkt.main_propellant_kg if self.vehicle.use_v60_core_physics else None,
            )
        else:
            alpha_om = 0.65 if self.sensor_config.gyro_noise_deg_s > 0.0 else 1.0
            self._last_omega_filt += alpha_om * (om_now - self._last_omega_filt)
            om_out = self._last_omega_filt

        # Matched DOB (identical SOS H_filt on model torque inside _update_torque_bias_3d)
        self._update_torque_bias_3d(pkt, self.q, om_out)

        # Forward-propagate over observation delay [measurement_time_s -> time_s]
        delay = max(0.0, pkt.time_s - pkt.measurement_time_s)
        if delay > 1e-9:
            a_pred, _, _ = self._strapdown_world_accel(pkt, self.q, a_meas)
            p_now = self.p + self.v * delay + 0.5 * a_pred * (delay * delay)
            v_now = self.v + a_pred * delay
            dq_lat = axis_angle_to_quat_wxyz(om_out, float(np.linalg.norm(om_out)) * delay)
            q_now = normalize_quat_wxyz(quat_multiply_wxyz(self.q, dq_lat), canonical=True)
        else:
            p_now = self.p
            v_now = self.v
            q_now = self.q

        gim_now, thr_now, fins_now = self._predict_actuators(pkt)
        return EstimatedState3D(
            time_s=pkt.time_s,
            pos_enu_m=(float(p_now[0]), float(p_now[1]), float(p_now[2])),
            vel_enu_m_s=(float(v_now[0]), float(v_now[1]), float(v_now[2])),
            quat_wxyz=(float(q_now[0]), float(q_now[1]), float(q_now[2]), float(q_now[3])),
            omega_body_rad_s=(float(om_out[0]), float(om_out[1]), float(om_out[2])),
            accel_bias_world_m_s2=(
                float(self._a_dist_world[0]),
                float(self._a_dist_world[1]),
                float(self._a_dist_world[2]),
            ),
            gyro_bias_body_rad_s=(float(self.b_g[0]), float(self.b_g[1]), float(self.b_g[2])),
            torque_bias_body_nm=(
                float(self.torque_bias_body_nm[0]),
                float(self.torque_bias_body_nm[1]),
                float(self.torque_bias_body_nm[2]),
            ),
            main_propellant_kg=(
                self._m_kf_kg
                if (self.gnc_v2.use_v65_smooth_gnc and self._has_m_kf and (not pkt.on_pad))
                else pkt.main_propellant_kg
            ),
            rcs_propellant_kg=pkt.rcs_propellant_kg,
            gear_extension=pkt.gear_extension,
            fin_deflection_rad=fins_now,
            fin_extension=pkt.fin_extension,
            gimbal_rad=gim_now,
            engine_throttle=thr_now,
            upper_attached=pkt.upper_attached,
            on_pad=pkt.on_pad,
            touchdown_detected=pkt.touchdown_detected,
            active_engines=pkt.active_engines,
            restarts_used=pkt.restarts_used,
            gps_blackout=self._in_gps_blackout,
            radar_foot_height_m=self._radar_foot_height_m,
        )

    def observe(self, pkt: TelemetryPacket3D) -> EstimatedState3D:
        """Run one 15-state MEKF predict+update cycle and forward-propagate over sensor latency."""
        if self.gnc_v2.use_strapdown_mekf:
            return self._observe_strapdown_v2(pkt)
        p_meas = np.asarray(pkt.pos_enu_m, dtype=np.float64)
        v_meas = np.asarray(pkt.vel_enu_m_s, dtype=np.float64)
        q_meas = normalize_quat_wxyz(pkt.quat_wxyz, canonical=True)
        om_meas = np.asarray(pkt.omega_body_rad_s, dtype=np.float64)

        if not self.initialized:
            self.p = p_meas.copy()
            self.v = v_meas.copy()
            self.q = q_meas.copy()
            self.last_meas_t = pkt.measurement_time_s
            self._last_omega_filt = om_meas.copy()
            self.initialized = True
        else:
            dt = pkt.measurement_time_s - self.last_meas_t
            if dt > 1e-9:
                # 1. Propagate nominal state with bias-corrected gyro and nominal model + b_a
                om_corr = om_meas - self.b_g
                a_nom = self._nominal_world_accel(pkt, self.q, om_corr)
                a_eff = a_nom + self.b_a
                self.p = self.p + self.v * dt + 0.5 * a_eff * (dt * dt)
                self.v = self.v + a_eff * dt
                dq = axis_angle_to_quat_wxyz(om_corr, float(np.linalg.norm(om_corr)) * dt)
                self.q = normalize_quat_wxyz(quat_multiply_wxyz(self.q, dq), canonical=True)

                # 2. Propagate 15x15 error-state covariance
                cpp = get_cpp_backend()
                if cpp is not None:
                    self.P = cpp.mekf_v1_propagate_cov(self.P, om_corr, float(dt))
                else:
                    f_mat = np.eye(15, dtype=np.float64)
                    f_mat[0:3, 3:6] = np.eye(3) * dt
                    f_mat[3:6, 9:12] = np.eye(3) * dt
                    f_mat[6:9, 6:9] = np.eye(3) - _skew(om_corr) * dt
                    f_mat[6:9, 12:15] = -np.eye(3) * dt

                    q_proc = np.diag(
                        [1e-4 * dt] * 3
                        + [0.25 * dt] * 3
                        + [2e-5 * dt] * 3
                        + [0.8 * dt] * 3
                        + [1e-6 * dt] * 3
                    )
                    self.P = f_mat @ self.P @ f_mat.T + q_proc
                self.last_meas_t = pkt.measurement_time_s

            # 3. Measurement update (skipped if packet was dropped)
            if not pkt.packet_dropped:
                dp_innov = p_meas - self.p
                dv_innov = v_meas - self.v
                dq_err = quat_multiply_wxyz(quat_conjugate_wxyz(self.q), q_meas)
                if dq_err[0] < 0.0:
                    dq_err = -dq_err
                dth_innov = 2.0 * dq_err[1:4]
                y_innov = np.concatenate([dp_innov, dv_innov, dth_innov])
                self._joseph_update(self.H_meas, self.R_meas, y_innov, gain_scale=1.0, ba_clip=4.5)

        # Low-pass filter bias-corrected angular rate for smooth derivative control
        om_now = om_meas - self.b_g
        if self._csi_omega_filter is not None:
            om_out = self._csi_omega_filter.filter_sample(
                om_now,
                upper_attached=pkt.upper_attached,
                main_prop_kg=pkt.main_propellant_kg if self.vehicle.use_v60_core_physics else None,
            )
        else:
            alpha_om = 0.65 if self.sensor_config.gyro_noise_deg_s > 0.0 else 1.0
            self._last_omega_filt += alpha_om * (om_now - self._last_omega_filt)
            om_out = self._last_omega_filt

        # Causal 3-axis unmodeled disturbance torque observer (rejects external roll/aero torque)
        self._update_torque_bias_3d(pkt, self.q, om_out)

        # Forward-propagate over observation delay [measurement_time_s -> time_s]
        delay = max(0.0, pkt.time_s - pkt.measurement_time_s)
        if delay > 1e-9:
            a_pred = self._nominal_world_accel(pkt, self.q, om_out) + self.b_a
            p_now = self.p + self.v * delay + 0.5 * a_pred * (delay * delay)
            v_now = self.v + a_pred * delay
            dq_lat = axis_angle_to_quat_wxyz(om_out, float(np.linalg.norm(om_out)) * delay)
            q_now = normalize_quat_wxyz(quat_multiply_wxyz(self.q, dq_lat), canonical=True)
        else:
            p_now = self.p
            v_now = self.v
            q_now = self.q

        gim_now, thr_now, fins_now = self._predict_actuators(pkt)
        return EstimatedState3D(
            time_s=pkt.time_s,
            pos_enu_m=(float(p_now[0]), float(p_now[1]), float(p_now[2])),
            vel_enu_m_s=(float(v_now[0]), float(v_now[1]), float(v_now[2])),
            quat_wxyz=(float(q_now[0]), float(q_now[1]), float(q_now[2]), float(q_now[3])),
            omega_body_rad_s=(float(om_out[0]), float(om_out[1]), float(om_out[2])),
            accel_bias_world_m_s2=(float(self.b_a[0]), float(self.b_a[1]), float(self.b_a[2])),
            gyro_bias_body_rad_s=(float(self.b_g[0]), float(self.b_g[1]), float(self.b_g[2])),
            torque_bias_body_nm=(
                float(self.torque_bias_body_nm[0]),
                float(self.torque_bias_body_nm[1]),
                float(self.torque_bias_body_nm[2]),
            ),
            main_propellant_kg=(
                self._m_kf_kg
                if (self.gnc_v2.use_v65_smooth_gnc and self._has_m_kf and (not pkt.on_pad))
                else pkt.main_propellant_kg
            ),
            rcs_propellant_kg=pkt.rcs_propellant_kg,
            gear_extension=pkt.gear_extension,
            fin_deflection_rad=fins_now,
            fin_extension=pkt.fin_extension,
            gimbal_rad=gim_now,
            engine_throttle=thr_now,
            upper_attached=pkt.upper_attached,
            on_pad=pkt.on_pad,
            touchdown_detected=pkt.touchdown_detected,
            active_engines=pkt.active_engines,
            restarts_used=pkt.restarts_used,
        )

    def _update_torque_bias_3d(
        self, pkt: TelemetryPacket3D, q_wxyz: NDArray[np.float64], om_b: NDArray[np.float64]
    ) -> None:
        """Estimate unmodeled 3-axis external disturbance torque causally from angular rate."""
        matched_dob = self.gnc_v2.use_structural_filter
        if (
            ((not matched_dob) and pkt.upper_attached)
            or pkt.on_pad
            or pkt.touchdown_detected
            or (self._sep_time_s is not None and pkt.measurement_time_s < self._sep_time_s + 0.35)
        ):
            self._prev_ang_sample = None
            self._has_mom_dob = False
            self.torque_bias_body_nm[:] = 0.0
            if self._csi_dob_torque_filter is not None:
                self._csi_dob_torque_filter.reset((0.0, 0.0), upper_attached=pkt.upper_attached)
            return
        if pkt.packet_dropped:
            # Hold last estimated disturbance torque bias across transient packet dropouts
            return

        mass = self._nominal_mass(pkt)
        mp = self._mass_props(mass, pkt.gear_extension, pkt.upper_attached, pkt.rcs_propellant_kg)
        i_vec = np.asarray(mp.inertia_diag_kg_m2, dtype=np.float64)
        cur = (
            pkt.measurement_time_s,
            om_b.copy(),
            i_vec.copy(),
            q_wxyz.copy(),
            self.p.copy(),
            self.v.copy(),
            max(0.0, min(1.0, pkt.engine_throttle)),
            pkt.gimbal_rad,
            pkt.fin_deflection_rad,
            pkt.fin_extension,
        )
        prev = self._prev_ang_sample
        if prev is not None and pkt.measurement_time_s <= prev[0] + 1e-9:
            return
        self._prev_ang_sample = cur
        if prev is None:
            return

        dt = pkt.measurement_time_s - prev[0]
        if dt <= 1e-5 or dt > 0.25:
            return

        # Average executed RCS command & active engine mask over [prev_t, meas_t]
        rcs_avg = np.zeros(3, dtype=np.float64)
        mask_exec: tuple[bool, ...] | None = None
        if self.command_history:
            for end_t, cmd in reversed(self.command_history):
                if end_t - self.control_dt_s <= pkt.measurement_time_s + 1e-9:
                    if pkt.rcs_propellant_kg > 0.0:
                        rcs_avg = np.asarray(cmd.rcs_torque_nm, dtype=np.float64)
                    mask_exec = cmd.engine_mask_7
                    break

        om_mid = 0.5 * (prev[1] + om_b)
        q_aligned = q_wxyz if float(prev[3] @ q_wxyz) >= 0.0 else -q_wxyz
        q_mid = normalize_quat_wxyz(prev[3] + q_aligned, canonical=True)
        p_mid = 0.5 * (prev[4] + self.p)
        v_mid = 0.5 * (prev[5] + self.v)
        thr_mid = 0.5 * (prev[6] + cur[6])
        gim_mid = (0.5 * (prev[7][0] + cur[7][0]), 0.5 * (prev[7][1] + cur[7][1]))
        fin_mid = tuple(0.5 * (prev[8][k] + cur[8][k]) for k in range(4))
        fext_mid = 0.5 * (prev[9] + cur[9])

        t_mid = 0.5 * (prev[0] + pkt.measurement_time_s)
        if self.gnc_v2.use_v65_smooth_gnc and self.gnc_v2.use_v65_allocator:
            for ax_p in range(3):
                lo_pwm = 250.0 if ax_p < 2 else 60.0
                u_p = max(0.0, min(1.0, (abs(float(rcs_avg[ax_p])) - 0.5 * lo_pwm) / lo_pwm))
                rcs_avg[ax_p] *= u_p * u_p * (3.0 - 2.0 * u_p)
        srp_drag_mid, srp_cp_mid = self._nominal_srp_terms(
            float(p_mid[2]), v_mid, q_mid, thr_mid, pkt.upper_attached, t_mid
        )
        tr_cp_mid = self._nominal_transonic_cp_shift_m(
            float(p_mid[2]), v_mid, pkt.upper_attached, t_mid
        )
        n_eng_dob = (
            int(pkt.active_engines)
            if (
                self.vehicle.use_v60_core_physics
                and self.gnc_v2.use_v70_ground_vortex_ff
                and int(pkt.active_engines) > 0
            )
            else 7
        )
        ft = compute_forces_and_torques_3d(
            altitude_m=float(p_mid[2]),
            vel_enu_m_s=v_mid,
            quat_wxyz=q_mid,
            omega_body_rad_s=om_mid,
            cg_station_m=mp.cg_station_m,
            throttle_actual=thr_mid,
            gimbal_rad=gim_mid,
            rcs_torque_body_nm=(float(rcs_avg[0]), float(rcs_avg[1]), float(rcs_avg[2])),
            fin_deflection_rad=(fin_mid[0], fin_mid[1], fin_mid[2], fin_mid[3]),
            fin_extension=fext_mid,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=t_mid,
            vehicle=self.vehicle,
            upper_attached=pkt.upper_attached,
            axial_drag_multiplier=srp_drag_mid,
            cp_shift_m=srp_cp_mid + tr_cp_mid,
            active_engines=n_eng_dob,
        )
        tau_model = np.asarray(ft.torque_body_nm, dtype=np.float64)
        if (
            self.gnc_v2.use_fdir_v2
            and mask_exec is not None
            and ft.thrust_n > 1.0
            and len(mask_exec) == 7
        ):
            active_idx = [i for i in range(7) if mask_exec[i]]
            if active_idx:
                g_lim_m = radians(self.vehicle.propulsion.gimbal_limit_deg)
                gy_m, gx_m = float(gim_mid[0]), float(gim_mid[1])
                g_mag_m = hypot(gy_m, gx_m)
                if g_mag_m > g_lim_m and g_mag_m > 1e-12:
                    sc_gm = g_lim_m / g_mag_m
                    gy_m *= sc_gm
                    gx_m *= sc_gm
                    g_mag_m = g_lim_m
                if g_mag_m > 1e-12:
                    s_gm = sin(g_mag_m) / g_mag_m
                    ux_m, uy_m, uz_m = gy_m * s_gm, gx_m * s_gm, cos(g_mag_m)
                else:
                    ux_m, uy_m, uz_m = 0.0, 0.0, 1.0
                t_per = ft.thrust_n / len(active_idx)
                tx_m, ty_m, tz_m = t_per * ux_m, t_per * uy_m, t_per * uz_m
                ax_t = sum(ENGINE_NOZZLE_XY_M[i][1] * tz_m for i in active_idx)
                ay_t = sum(-ENGINE_NOZZLE_XY_M[i][0] * tz_m for i in active_idx)
                az_t = sum(
                    ENGINE_NOZZLE_XY_M[i][0] * ty_m - ENGINE_NOZZLE_XY_M[i][1] * tx_m
                    for i in active_idx
                )
                tau_model = tau_model + np.array([ax_t, ay_t, az_t], dtype=np.float64)
        if matched_dob and self._csi_dob_torque_filter is not None:
            # Matched DOB (CDR C1): filter model torque with identical H_filt as gyro omega
            tau_model = self._csi_dob_torque_filter.filter_sample(
                tau_model,
                upper_attached=pkt.upper_attached,
                main_prop_kg=pkt.main_propellant_kg if self.vehicle.use_v60_core_physics else None,
            )

        i_mid = 0.5 * (prev[2] + i_vec)
        om0, om1, om2 = float(om_mid[0]), float(om_mid[1]), float(om_mid[2])
        im0, im1, im2 = float(i_mid[0]), float(i_mid[1]), float(i_mid[2])
        # Exact Euler gyroscopic term: om x (I * om) without np.cross overhead
        gyro_x = (im2 - im1) * om1 * om2
        gyro_y = (im0 - im2) * om2 * om0
        gyro_z = (im1 - im0) * om0 * om1
        d_l_dt = np.array(
            [
                (float(i_vec[0]) * float(om_b[0]) - float(prev[2][0]) * float(prev[1][0])) / dt
                + gyro_x,
                (float(i_vec[1]) * float(om_b[1]) - float(prev[2][1]) * float(prev[1][1])) / dt
                + gyro_y,
                (float(i_vec[2]) * float(om_b[2]) - float(prev[2][2]) * float(prev[1][2])) / dt
                + gyro_z,
            ],
            dtype=np.float64,
        )
        res_3 = d_l_dt - tau_model
        asds_eb_idle_dob = False
        land_low_q_dob = False
        vac_coast_dob = False
        if matched_dob:
            # CDR Rev 3.1 §3.1 locked Matched DOB time constants & bounds
            asds_glide_dob = (
                (self.gnc_v2.use_asds_landing or self.gnc_v2.use_block2_margin_hardening)
                and (not pkt.upper_attached)
                and (pkt.engine_throttle < 0.01)
                and (pkt.fin_extension > 0.5)
            )
            asds_eb_idle_dob = (
                (
                    self.gnc_v2.use_asds_landing
                    or (
                        self.gnc_v2.use_v70_ground_vortex_ff
                        and (not self.sensor_fdir_gyro_fault)
                        and (not self.sensor_fdir_cusum_gyro)
                    )
                )
                and (not pkt.upper_attached)
                and (0.01 <= pkt.engine_throttle < 0.12)
                and (pkt.fin_extension > 0.5)
                and ((not self.gnc_v2.use_block2_margin_hardening) or (float(self.p[2]) > 5_000.0))
            )
            block2_ign_dob = (
                self.gnc_v2.use_block2_margin_hardening
                and (not pkt.upper_attached)
                and (pkt.engine_throttle >= 0.01)
                and (float(ft.dynamic_pressure_pa) > 3_500.0)
            )
            land_low_q_dob = (
                self.gnc_v2.use_v70_ground_vortex_ff
                and (not pkt.upper_attached)
                and (pkt.engine_throttle >= 0.01)
                and (float(self.p[2]) < 3_500.0)
                and (float(ft.dynamic_pressure_pa) > 80.0)
            )
            vac_coast_dob = (
                self.gnc_v2.use_v70_ground_vortex_ff
                and (not pkt.upper_attached)
                and (pkt.engine_throttle < 0.01)
                and (float(ft.dynamic_pressure_pa) < 350.0)
                and (float(self.p[2]) > 35_000.0)
                and (float(pkt.time_s) > 155.0)
            )
            u_q_gl = max(0.0, min(1.0, (float(ft.dynamic_pressure_pa) - 12_000.0) / 3_000.0))
            s_q_gl = u_q_gl * u_q_gl * (3.0 - 2.0 * u_q_gl)
            tau_gl = (
                (
                    0.08 - 0.022 * s_q_gl
                    if self.gnc_v2.use_asds_landing
                    else (
                        0.08 - 0.015 * s_q_gl
                        if self.vehicle.use_v50_full_thermo_tvc
                        else (
                            0.08 + 0.22 * s_q_gl
                            if self.vehicle.use_v43_hoverslam_sep
                            else 0.08 + 0.04 * s_q_gl
                        )
                    )
                )
                if self.gnc_v2.use_block2_margin_hardening
                else 0.08 + 0.10 * s_q_gl
            )
            tau_xy = (
                0.08
                if asds_eb_idle_dob
                else (
                    tau_gl
                    if asds_glide_dob
                    else (0.14 if block2_ign_dob else (0.095 if land_low_q_dob else 0.50))
                )
            )
            tau_z = 0.25
            bounds = (
                (700_000.0, 700_000.0, 18_000.0)
                if asds_eb_idle_dob
                else (
                    (680_000.0, 680_000.0, 18_000.0)
                    if asds_glide_dob
                    else (300_000.0, 300_000.0, 18_000.0)
                )
            )
        else:
            tau_xy = 0.26 if self.sensor_config.gyro_noise_deg_s > 0.0 else 0.14
            tau_z = 0.10
            bounds = (120_000.0, 120_000.0, 12_000.0)
        if self.gnc_v2.use_v65_smooth_gnc:
            # L8.4: Angular-Momentum-Domain PWM-Aware DOB (zero 1/dt gyro differentiation!)
            is_glide_dob = matched_dob and asds_glide_dob
            is_eb_idle_dob = matched_dob and asds_eb_idle_dob
            u_q_gl_v82 = max(0.0, min(1.0, (float(ft.dynamic_pressure_pa) - 7_500.0) / 2_500.0))
            s_q_gl_v82 = u_q_gl_v82 * u_q_gl_v82 * (3.0 - 2.0 * u_q_gl_v82)
            tau_gl_v82 = 0.085 - 0.041 * s_q_gl_v82
            v82_rtls_dob = self.gnc_v2.use_v82_zerohover_glide and (
                not self.gnc_v2.use_asds_landing
            )
            tau_xy_m = (
                tau_gl_v82
                if (
                    self.gnc_v2.use_v82_zerohover_glide
                    and (is_glide_dob or (v82_rtls_dob and is_eb_idle_dob))
                )
                else (
                    max(tau_xy, 0.085)
                    if (is_glide_dob or is_eb_idle_dob)
                    else (
                        max(tau_xy, 0.095)
                        if (matched_dob and land_low_q_dob)
                        else max(tau_xy, 0.16)
                    )
                )
            )
            tau_z_m = 0.10 if (matched_dob and vac_coast_dob) else 0.22
            tau_obs = (tau_xy_m, tau_xy_m, tau_z_m)
            l_meas = (
                float(i_vec[0]) * float(om_b[0]),
                float(i_vec[1]) * float(om_b[1]),
                float(i_vec[2]) * float(om_b[2]),
            )
            if not self._has_mom_dob:
                self._l_hat_body = np.array(
                    [
                        float(prev[2][0]) * float(prev[1][0]),
                        float(prev[2][1]) * float(prev[1][1]),
                        float(prev[2][2]) * float(prev[1][2]),
                    ],
                    dtype=np.float64,
                )
                self._prev_dob_tau = tau_obs
                self._has_mom_dob = True
            elif self.gnc_v2.use_v82_zerohover_glide and float(ft.dynamic_pressure_pa) > 500.0:
                for ax_i in range(3):
                    if (
                        abs(tau_obs[ax_i] - self._prev_dob_tau[ax_i]) > 1e-6
                        and self._prev_dob_tau[ax_i] > 1e-6
                    ):
                        prev_l = float(prev[2][ax_i]) * float(prev[1][ax_i])
                        ratio = tau_obs[ax_i] / self._prev_dob_tau[ax_i]
                        self._l_hat_body[ax_i] = prev_l - ratio * (
                            prev_l - float(self._l_hat_body[ax_i])
                        )
            self._prev_dob_tau = tau_obs
            gyro_v = (gyro_x, gyro_y, gyro_z)
            for ax_i in range(3):
                self._l_hat_body[ax_i] = float(self._l_hat_body[ax_i]) + dt * (
                    float(tau_model[ax_i]) - gyro_v[ax_i] + float(self.torque_bias_body_nm[ax_i])
                )
                d_raw = (l_meas[ax_i] - float(self._l_hat_body[ax_i])) / tau_obs[ax_i]
                d_clamped = max(-bounds[ax_i], min(bounds[ax_i], d_raw))
                self.torque_bias_body_nm[ax_i] = d_clamped
                if d_clamped != d_raw:
                    self._l_hat_body[ax_i] = l_meas[ax_i] - tau_obs[ax_i] * d_clamped
            return
        alphas = (
            1.0 - exp(-dt / tau_xy),
            1.0 - exp(-dt / tau_xy),
            1.0 - exp(-dt / tau_z),
        )
        for ax_i in range(3):
            r_c = max(-bounds[ax_i], min(bounds[ax_i], float(res_3[ax_i])))
            upd = float(self.torque_bias_body_nm[ax_i]) + alphas[ax_i] * (
                r_c - float(self.torque_bias_body_nm[ax_i])
            )
            self.torque_bias_body_nm[ax_i] = max(-bounds[ax_i], min(bounds[ax_i], upd))

    def reset_torque_bias_on_reconfig(
        self, *, upper_attached: bool, reset_roll: bool = False
    ) -> None:
        """Clear stale pre-isolation torque bias & Matched-DOB SOS filter state on FDIR switch."""
        if reset_roll:
            self.torque_bias_body_nm[2] = 0.0
            if self._has_mom_dob and self._prev_ang_sample is not None:
                self._l_hat_body[2] = float(self._prev_ang_sample[2][2]) * float(
                    self._prev_ang_sample[1][2]
                )
            if self.vehicle.use_v60_core_physics:
                # L10.2: Keep _prev_ang_sample intact so pitch/yaw DOB is never frozen on Fin-Jam!
                return
        else:
            self.torque_bias_body_nm[0:2] = 0.0
            if self._csi_dob_torque_filter is not None:
                self._csi_dob_torque_filter.reset((0.0, 0.0), upper_attached=upper_attached)
            self._has_mom_dob = False
        self._prev_ang_sample = None

    def damp_roll_torque_bias(self, factor: float) -> None:
        """L10.2: Smoothly damp roll DOB bias without disturbing pitch/yaw DOB state."""
        f = max(0.0, min(1.0, float(factor)))
        self.torque_bias_body_nm[2] *= f
        if self._has_mom_dob and self._prev_ang_sample is not None:
            l_z = float(self._prev_ang_sample[2][2]) * float(self._prev_ang_sample[1][2])
            self._l_hat_body[2] = l_z - (l_z - float(self._l_hat_body[2])) * f

    def reset_for_separation(
        self, p_new: NDArray[np.float64], v_new: NDArray[np.float64], time_s: float = 0.0
    ) -> None:
        """Reset linear accel residual bias cleanly across the cold separation discontinuity."""
        if not self.gnc_v2.use_strapdown_mekf:
            self.p = p_new.copy()
            self.v = v_new.copy()
            self.b_a[:] = 0.0
        else:
            if not self._in_gps_blackout:
                self.p = p_new.copy()
                self.v = v_new.copy()
            # Clear stale pre-separation pos/vel <-> attitude/bias cross-covariance across the
            # discontinuous COM & separation-impulse step so vacuum-coast GPS never corrupts roll!
            self.P[0:6, 6:15] = 0.0
            self.P[6:15, 0:6] = 0.0
            self.P[0:3, 0:3] = np.diag([0.5, 0.5, 0.5])
            self.P[3:6, 3:6] = np.diag([0.25, 0.25, 0.25])
            self._a_dist_world[:] = 0.0
            if self._csi_omega_filter is not None:
                if self.vehicle.use_v60_core_physics:
                    self._csi_omega_filter.set_regime(
                        upper_attached=False,
                        bumpless_xy=self._csi_omega_filter.last_output_xy,
                    )
                else:
                    self._csi_omega_filter.set_regime(upper_attached=False, bumpless_xy=(0.0, 0.0))
            if self._csi_dob_torque_filter is not None:
                self._csi_dob_torque_filter.reset((0.0, 0.0), upper_attached=False)
        self.torque_bias_body_nm[:] = 0.0
        self._prev_ang_sample = None
        self._has_mom_dob = False
        self._sep_time_s = time_s
        _ = quat_to_rotmat(self.q)
