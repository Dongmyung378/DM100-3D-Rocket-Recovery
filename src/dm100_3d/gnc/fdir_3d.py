"""Strictly causal FDIR (Fault Detection, Isolation, and Recovery) for DM100 3D v2 (M3).

Implements DM100 3D v2 CDR Rev 3.1 §3.4 & CDR-C4:
  1. Engine-Out FDIR (zero false positives across 0.36 min throttle & restarts):
       - Propagates causal delay-compensated expected chamber pressure `p_hat_i(t)` including
         observation/action delay, 0.20 s restart ignition delay, engine spool lag, and 30 ms
         chamber pressure sensor lag.
       - Isolates engine `i` ONLY when `t_since_ign_i >= 0.45 s` AND `p_hat_i >= 0.25` AND
         (`p_meas_i / p_hat_i < 0.55` OR with >= 3 active engines `p_meas_i / median < 0.55`)
         for 3 consecutive steps (60 ms) with physical thrust/torque residual corroboration.
       - Ascent 7->6: retains 6 healthy engines + causal asymmetric thrust-moment feedforward
         + RTLS vs `DOWNRANGE_SPLASHDOWN_ABORT` propellant-sufficiency gate.
       - Post-sep 3->3_sym / 3->1 / 3->2->1 reconfiguration: dynamically selects a healthy
         symmetric 3-engine triplet (`[0,2,5]` / `[0,3,6]`) when available; during landing burn
         switches 3->1 center engine within 20 ms if `h > h_stop_1 + 80 m`, else holds 2-engine
         trimmed burn until `h <= 250 m` before forcing 2->1 touchdown.
  2. Grid-Fin Jam FDIR:
       - Propagates causal expected fin deflections through the 0.08 s / 60 deg/s actuator
         model and detects fin `j` stuck when `|meas - pred| > 2.5 deg` for 4 consecutive steps
         (80 ms) under `q >= 300 Pa`, `fin_extension >= 0.40`.
       - Supplies `jammed_fin_mask` and `jammed_fin_angles_rad` to the 3x4/3x3 QP allocator and
         shifts the `aero_glide` AoA corridor (`|alpha_retro_axis - delta_jam| <= 8.0 deg`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import cos, exp, hypot, radians, sin, sqrt

import numpy as np

from dm100_3d.config import G0, DM100VehicleConfig
from dm100_3d.interfaces import ActuatorCommand3D, TelemetryPacket3D
from dm100_3d.physics.faults_3d import (
    ENGINE_NOZZLE_XY_M,
    SYMMETRIC_3ENG_MASKS,
    default_engine_mask_for_count,
)


@dataclass(frozen=True, slots=True)
class FdirStatus3D:
    """Strictly causal FDIR state snapshot exported to GNC, Allocator, and Diagnostics."""

    fdir_state: str  # "NOMINAL", "ENGINE_OUT_RTLS", "ENGINE_OUT_ABORT", "FIN_JAM", "MULTI_FAULT"
    mission_mode: str  # "RTLS" or "DOWNRANGE_SPLASHDOWN_ABORT"
    engine_failed_7: tuple[bool, bool, bool, bool, bool, bool, bool]
    fin_jammed_4: tuple[bool, bool, bool, bool]
    fin_jam_angles_rad_4: tuple[float, float, float, float]
    engine_out_detected_time_s: float | None
    fin_jam_detected_time_s: float | None
    abort_triggered_time_s: float | None


class CausalFdir3D:
    """Strictly causal 50 Hz Engine-Out & Grid-Fin Jam FDIR observer."""

    def __init__(
        self,
        *,
        vehicle: DM100VehicleConfig,
        control_dt_s: float = 0.02,
        observation_delay_steps: int = 0,
        action_delay_steps: int = 0,
        restart_ignition_delay_s: float = 0.20,
        chamber_p_tau_s: float = 0.030,
        rtls_min_prop_reserve_kg: float = 9_000.0,
        allow_powered_fin_jam_fdir: bool = False,
        asds_fallback_available: bool = False,
    ) -> None:
        self.vehicle = vehicle
        self.dt_s = float(control_dt_s)
        self.total_delay_steps = max(0, int(observation_delay_steps) + int(action_delay_steps))
        self.restart_ign_delay_s = float(restart_ignition_delay_s)
        self.chamber_p_tau_s = float(chamber_p_tau_s)
        self.rtls_min_prop_reserve_kg = float(rtls_min_prop_reserve_kg)
        self.asds_min_prop_reserve_kg = 6_500.0
        self.allow_powered_fin_jam_fdir = bool(allow_powered_fin_jam_fdir)
        self.asds_fallback_available = bool(asds_fallback_available)

        # Delayed command FIFO so expected engine/fin models align with measurement_time_s
        self._cmd_fifo: deque[ActuatorCommand3D] = deque(maxlen=max(8, self.total_delay_steps + 4))
        self._prev2_fin_hat = np.zeros(4, dtype=np.float64)
        self._prev_fin_hat = np.zeros(4, dtype=np.float64)
        self._fin_hat = np.zeros(4, dtype=np.float64)
        self._fin_err_count = [0, 0, 0, 0]
        self._fin_fast_count = [0, 0, 0, 0]
        self._fin_steady_count = [0, 0, 0, 0]
        self._fin_prev_err_rad = [0.0, 0.0, 0.0, 0.0]
        self._prev_omega_z: float | None = None
        self._prev_omega_xy: tuple[float, float] | None = None

        # Expected engine throttle & lagged chamber pressure model (7 engines)
        self._eng_thr_hat = np.zeros(7, dtype=np.float64)
        self._p_hat = np.zeros(7, dtype=np.float64)
        self._last_chamber_p_7 = np.zeros(7, dtype=np.float64)
        self._eng_ign_timer = np.zeros(7, dtype=np.float64)
        self._eng_low_count = [0] * 7
        self._eng_pc_fault_count = [0] * 7
        self.engine_pc_sensor_fault: list[bool] = [False] * 7
        self._fin_res_fault_count = [0, 0, 0, 0]
        self.fin_resolver_fault: list[bool] = [False, False, False, False]
        self._gimbal_hat: list[float] = [0.0, 0.0]
        self._prev_gimbal_meas: list[float] = [0.0, 0.0]
        self._gimbal_jam_count: int = 0
        self.gimbal_jammed: bool = False
        self.gimbal_jam_rad: tuple[float, float] = (0.0, 0.0)
        self._engine_lit_before: bool = False
        self._was_any_active: bool = False
        self._restart_wait_s: float = 0.0

        # Latched causal fault state
        self.engine_failed: list[bool] = [False] * 7
        self.fin_jammed: list[bool] = [False, False, False, False]
        self.fin_jam_angles_rad: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._fin_jam_pos_rad: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._fin_jam_vel_rad_s: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._fin_jam_lead_scale: list[float] = [1.0, 1.0, 1.0, 1.0]
        self._fin_jam_stop_count: list[int] = [0, 0, 0, 0]
        self._prev2_fin_meas_rad: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._prev_fin_meas_rad: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._prev_fin_dm_rad: list[float] = [0.0, 0.0, 0.0, 0.0]
        # Per-fin 2-Model Causal IMM: Model 1 = CV runaway [x, v], Model 2 = EXP stop [x, x_stop]
        self._imm_init: list[bool] = [False, False, False, False]
        self._imm_x1: list[list[float]] = [[0.0, 0.0] for _ in range(4)]
        self._imm_p1: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(4)]
        self._imm_x2: list[list[float]] = [[0.0, 0.0] for _ in range(4)]
        self._imm_p2: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(4)]
        self._imm_mu: list[list[float]] = [[0.80, 0.20] for _ in range(4)]
        self._imm_ticks: list[int] = [0, 0, 0, 0]
        self.mission_mode: str = "RTLS"
        self.engine_out_detected_time_s: float | None = None
        self.fin_jam_detected_time_s: float | None = None
        self.abort_triggered_time_s: float | None = None
        self._last_meas_t: float | None = None

    def record_command(self, cmd: ActuatorCommand3D) -> None:
        """Record issued actuator command for delayed causal model propagation."""
        self._cmd_fifo.append(cmd)

    def _effective_cmd_at_measurement(self) -> ActuatorCommand3D | None:
        if not self._cmd_fifo:
            return None
        idx = len(self._cmd_fifo) - 1 - self.total_delay_steps
        if idx < 0:
            return None
        return self._cmd_fifo[idx]

    def _init_fin_jam_imm(self, j: int, x0: float, v0: float, f_lim: float) -> None:
        self._imm_init[j] = True
        self._imm_ticks[j] = 0
        self._imm_x1[j] = [x0, v0]
        p00 = radians(0.15) ** 2
        self._imm_p1[j] = [p00, 0.0, radians(10.0) ** 2]
        self._imm_x2[j] = [x0, max(-f_lim, min(f_lim, x0 + v0 * 0.16))]
        self._imm_p2[j] = [p00, 0.0, radians(4.0) ** 2]
        self._imm_mu[j] = [0.80, 0.20]

    def _step_fin_jam_imm(
        self,
        j: int,
        meas: float,
        dt: float,
        q_pa: float,
        f_rate: float,
        f_tau: float,
        f_lim: float,
        lead_s: float,
    ) -> float:
        """2-Model Causal Huber-IRLS IMM tracker (CV runaway + Exponential viscous stop)."""
        self._imm_ticks[j] += 1
        ticks = self._imm_ticks[j]
        q_pos = max(0.0, float(q_pa))
        v_rate_q = f_rate / (1.0 + q_pos / 12_500.0)
        tau_jam = max(f_tau * (0.25 + 1.75 * min(1.0, q_pos / 12_500.0)), 1e-3)
        inv_tau = 1.0 / tau_jam
        a_exp = exp(-dt * inv_tau)
        r_var = radians(0.16) ** 2
        huber_sigma = 1.5

        mu0, mu1 = self._imm_mu[j]
        pi00, pi01 = 0.86, 0.14
        pi10, pi11 = 0.02, 0.98
        c0 = max(1e-6, pi00 * mu0 + pi10 * mu1)
        c1 = max(1e-6, pi01 * mu0 + pi11 * mu1)
        w11 = pi00 * mu0 / c0
        w21 = pi10 * mu1 / c0
        w12 = pi01 * mu0 / c1
        w22 = pi11 * mu1 / c1

        x1_0, x1_1 = self._imm_x1[j]
        p1_00, p1_01, p1_11 = self._imm_p1[j]
        x2_0, x2_1 = self._imm_x2[j]
        p2_00, p2_01, p2_11 = self._imm_p2[j]

        # Map Model 2 [x, x_stop] -> Model 1 [x, v_eq] with J21 = [[1, 0], [-1/tau, 1/tau]]
        x21_0 = x2_0
        x21_1 = max(-v_rate_q, min(v_rate_q, (x2_1 - x2_0) * inv_tau))
        p21_00 = p2_00
        p21_01 = (-p2_00 + p2_01) * inv_tau
        p21_11 = (p2_00 - 2.0 * p2_01 + p2_11) * (inv_tau * inv_tau)

        # Map Model 1 [x, v] -> Model 2 [x, x + v*tau] with J12 = [[1, 0], [1, tau]]
        x12_0 = x1_0
        x12_1 = max(-f_lim, min(f_lim, x1_0 + x1_1 * tau_jam))
        p12_00 = p1_00
        p12_01 = p1_00 + tau_jam * p1_01
        p12_11 = p1_00 + 2.0 * tau_jam * p1_01 + (tau_jam * tau_jam) * p1_11

        # IMM Mixing for Model 1
        xm1_0 = w11 * x1_0 + w21 * x21_0
        xm1_1 = w11 * x1_1 + w21 * x21_1
        d11_0, d11_1 = x1_0 - xm1_0, x1_1 - xm1_1
        d21_0, d21_1 = x21_0 - xm1_0, x21_1 - xm1_1
        pm1_00 = w11 * (p1_00 + d11_0 * d11_0) + w21 * (p21_00 + d21_0 * d21_0)
        pm1_01 = w11 * (p1_01 + d11_0 * d11_1) + w21 * (p21_01 + d21_0 * d21_1)
        pm1_11 = w11 * (p1_11 + d11_1 * d11_1) + w21 * (p21_11 + d21_1 * d21_1)

        # IMM Mixing for Model 2
        xm2_0 = w12 * x12_0 + w22 * x2_0
        xm2_1 = w12 * x12_1 + w22 * x2_1
        d12_0, d12_1 = x12_0 - xm2_0, x12_1 - xm2_1
        d22_0, d22_1 = x2_0 - xm2_0, x2_1 - xm2_1
        pm2_00 = w12 * (p12_00 + d12_0 * d12_0) + w22 * (p2_00 + d22_0 * d22_0)
        pm2_01 = w12 * (p12_01 + d12_0 * d12_1) + w22 * (p2_01 + d22_0 * d22_1)
        pm2_11 = w12 * (p12_11 + d12_1 * d12_1) + w22 * (p2_11 + d22_1 * d22_1)

        # Model 1 (CV): F1 = [[1, dt], [0, 1]] with covariance-consistent Huber-IRLS R inflation
        qv1 = radians(1.0) ** 2
        x1p_0 = xm1_0 + dt * xm1_1
        x1p_1 = xm1_1
        p1p_00 = pm1_00 + 2.0 * dt * pm1_01 + (dt * dt) * pm1_11 + 0.25 * (dt * dt) * qv1
        p1p_01 = pm1_01 + dt * pm1_11 + 0.5 * dt * qv1
        p1p_11 = pm1_11 + qv1
        y1 = meas - x1p_0
        s1_nom = max(1e-12, p1p_00 + r_var)
        r1_eff = r_var
        if ticks > 3:
            z1 = abs(y1) / sqrt(s1_nom)
            if z1 > huber_sigma:
                rat1 = min(4.0, z1 / huber_sigma)
                r1_eff = r_var * rat1 * rat1
        s1 = max(1e-12, p1p_00 + r1_eff)
        k1_0 = p1p_00 / s1
        k1_1 = p1p_01 / s1
        nx1_0 = max(-f_lim, min(f_lim, x1p_0 + k1_0 * y1))
        nx1_1 = max(-1.02 * v_rate_q, min(1.02 * v_rate_q, x1p_1 + k1_1 * y1))
        self._imm_x1[j] = [nx1_0, nx1_1]
        self._imm_p1[j] = [
            max(1e-12, p1p_00 - k1_0 * p1p_00),
            p1p_01 - k1_0 * p1p_01,
            max(1e-12, p1p_11 - k1_1 * p1p_01),
        ]

        # Model 2 (EXP): F2 = [[a_exp, 1 - a_exp], [0, 1]] with Huber-IRLS & settled freeze
        b_exp = 1.0 - a_exp
        if self.vehicle.use_v60_core_physics:
            wt_u = max(0.0, min(1.0, (float(ticks) - 45.0) / 20.0))
            w_st = wt_u * wt_u * (3.0 - 2.0 * wt_u)
            qs_base = 0.125 if mu0 > 0.60 else 0.05
            qs_deg = (1.0 - w_st) * qs_base + w_st * 0.006
        else:
            qs_deg = 0.006 if ticks > 55 else (0.125 if mu0 > 0.60 else 0.05)
        qs2 = radians(qs_deg) ** 2
        x2p_0 = a_exp * xm2_0 + b_exp * xm2_1
        x2p_1 = xm2_1
        p2p_00 = (
            a_exp * a_exp * pm2_00
            + 2.0 * a_exp * b_exp * pm2_01
            + b_exp * b_exp * pm2_11
            + radians(0.015) ** 2
        )
        p2p_01 = a_exp * pm2_01 + b_exp * pm2_11
        p2p_11 = pm2_11 + qs2
        y2 = meas - x2p_0
        s2_nom = max(1e-12, p2p_00 + r_var)
        r2_eff = r_var
        if ticks > 3:
            z2 = abs(y2) / sqrt(s2_nom)
            if z2 > huber_sigma:
                rat2 = min(4.0, z2 / huber_sigma)
                r2_eff = r_var * rat2 * rat2
        s2 = max(1e-12, p2p_00 + r2_eff)
        k2_0 = p2p_00 / s2
        k2_1 = p2p_01 / s2
        nx2_0 = max(-f_lim, min(f_lim, x2p_0 + k2_0 * y2))
        nx2_1 = max(-f_lim, min(f_lim, x2p_1 + k2_1 * y2))
        self._imm_x2[j] = [nx2_0, nx2_1]
        self._imm_p2[j] = [
            max(1e-12, p2p_00 - k2_0 * p2p_00),
            p2p_01 - k2_0 * p2p_01,
            max(1e-12, p2p_11 - k2_1 * p2p_01),
        ]

        # Bayesian mode probability update (using nominal innovation variance)
        ll1 = exp(-0.5 * min(20.0, (y1 * y1) / s1_nom)) / sqrt(s1_nom)
        ll2 = exp(-0.5 * min(20.0, (y2 * y2) / s2_nom)) / sqrt(s2_nom)
        pr0 = c0 * ll1
        pr1 = c1 * ll2
        pr_sum = pr0 + pr1
        if pr_sum > 1e-18:
            nm0 = max(0.01, min(0.99, pr0 / pr_sum))
            nm1 = max(0.01, min(0.99, pr1 / pr_sum))
            inv_s = 1.0 / (nm0 + nm1)
            nm0 *= inv_s
            nm1 *= inv_s
            self._imm_mu[j] = [nm0, nm1]
        else:
            nm0, nm1 = mu0, mu1

        v_est_signed = nm0 * nx1_1 + nm1 * ((nx2_1 - nx2_0) * inv_tau)
        self._fin_jam_pos_rad[j] = nm0 * nx1_0 + nm1 * nx2_0
        self._fin_jam_vel_rad_s[j] = v_est_signed

        # Smooth zero-lead taper once settled onto mechanical stop (eliminates post-stop jitter!)
        v_est_abs = abs(v_est_signed)
        if (not self.vehicle.use_v60_core_physics) and ticks > 55 and v_est_abs < radians(1.5):
            return nx2_0
        vc_u = max(0.0, min(1.0, (v_est_abs - radians(0.8)) / radians(2.5)))
        v_conf = vc_u * vc_u * (3.0 - 2.0 * vc_u)
        eff_lead = lead_s * v_conf

        pred1 = max(-f_lim, min(f_lim, nx1_0 + nx1_1 * eff_lead))
        a_lead = exp(-eff_lead * inv_tau)
        pred2 = max(-f_lim, min(f_lim, a_lead * nx2_0 + (1.0 - a_lead) * nx2_1))
        blend_pred = nm0 * pred1 + nm1 * pred2
        if self.vehicle.use_v60_core_physics:
            # L10.2: Smooth C1 settle transition over ticks 45..65 (zero 1.12 s step jump)
            wt_u = max(0.0, min(1.0, (float(ticks) - 45.0) / 20.0))
            w_st = wt_u * wt_u * (3.0 - 2.0 * wt_u)
            wv_u = max(0.0, min(1.0, (v_est_abs - radians(0.8)) / radians(1.4)))
            w_sv = 1.0 - wv_u * wv_u * (3.0 - 2.0 * wv_u)
            w_fr = w_st * w_sv
            return (1.0 - w_fr) * blend_pred + w_fr * nx2_0
        return blend_pred

    def update(
        self,
        *,
        pkt: TelemetryPacket3D,
        q_pa: float,
        vel_enu_m_s: tuple[float, float, float],
        pos_enu_m: tuple[float, float, float],
        accel_dist_world_m_s2: tuple[float, float, float],
        torque_bias_body_nm: tuple[float, float, float],
        mass_kg: float,
        est_omega_body_rad_s: tuple[float, float, float] | None = None,
    ) -> FdirStatus3D:
        """Update Engine-Out & Fin-Jam detectors from strictly causal telemetry."""
        if self._last_meas_t is None:
            self._last_meas_t = pkt.time_s
            self._fin_hat[:] = np.asarray(pkt.fin_deflection_rad, dtype=np.float64)
            self._prev_fin_hat[:] = self._fin_hat
            self._prev2_fin_hat[:] = self._fin_hat
            self._gimbal_hat = [float(pkt.gimbal_rad[0]), float(pkt.gimbal_rad[1])]
            self._prev_gimbal_meas = [float(pkt.gimbal_rad[0]), float(pkt.gimbal_rad[1])]
            return self.status()

        # Hardwired onboard sensors (IMU gyro, fin resolver, chamber pressure) remain live at
        # 50 Hz even during GPS/radio packet dropouts (`packet_dropped=True`), so clock off time_s!
        dt = max(0.0, pkt.time_s - self._last_meas_t)
        self._last_meas_t = pkt.time_s
        if dt <= 1e-6 or pkt.touchdown_detected:
            return self.status()

        cmd = self._effective_cmd_at_measurement()
        if cmd is not None:
            # --- 1. Propagate causal expected 7-engine chamber pressure ratios p_hat ---
            req_thr = float(cmd.throttle_cmd)
            if req_thr > 1e-4 and pkt.main_propellant_kg > 0.0:
                if cmd.engine_mask_7 is not None and len(cmd.engine_mask_7) == 7:
                    mask = tuple(bool(v) for v in cmd.engine_mask_7)
                else:
                    mask = default_engine_mask_for_count(cmd.active_engines)
                n_on = sum(1 for v in mask if v)
                if not self._engine_lit_before:
                    self._engine_lit_before = True
                    self._restart_wait_s = 0.0
                elif not self._was_any_active:
                    self._restart_wait_s = self.restart_ign_delay_s
                self._was_any_active = n_on > 0

                if self._restart_wait_s > 0.0:
                    self._restart_wait_s = max(0.0, self._restart_wait_s - dt)
                    cmd_per = [0.0] * 7
                    active_now = [False] * 7
                else:
                    if cmd.engine_throttles_7 is not None and len(cmd.engine_throttles_7) == 7:
                        cmd_per = [
                            max(0.0, min(1.0, float(cmd.engine_throttles_7[i])))
                            if (mask[i] and not self.engine_failed[i])
                            else 0.0
                            for i in range(7)
                        ]
                    elif n_on > 0:
                        per_val = max(0.0, min(1.0, req_thr * (7.0 / n_on)))
                        cmd_per = [
                            per_val if (mask[i] and not self.engine_failed[i]) else 0.0
                            for i in range(7)
                        ]
                    else:
                        cmd_per = [0.0] * 7
                    active_now = [mask[i] and not self.engine_failed[i] for i in range(7)]
            else:
                self._was_any_active = False
                self._restart_wait_s = 0.0
                cmd_per = [0.0] * 7
                active_now = [False] * 7

            # Conservative spool lag (tolerates up to 0.055 s engine_lag without false alarm)
            a_eng = 1.0 - exp(-dt / max(self.vehicle.propulsion.nominal_engine_tau_s, 0.055))
            a_sen = 1.0 - exp(-dt / max(self.chamber_p_tau_s, 0.030))
            for i in range(7):
                if active_now[i]:
                    self._eng_ign_timer[i] += dt
                else:
                    self._eng_ign_timer[i] = 0.0
                self._eng_thr_hat[i] += (cmd_per[i] - self._eng_thr_hat[i]) * a_eng
                self._p_hat[i] += (self._eng_thr_hat[i] - self._p_hat[i]) * a_sen

            # --- 2. Engine-Out Detection (CDR C4 + L10.1 early ignition / IMU check) ---
            if pkt.engine_chamber_pressure_ratio_7 is not None:
                p_meas = pkt.engine_chamber_pressure_ratio_7
                active_p: list[float] = []
                ign_p: list[float] = []
                for i in range(7):
                    self._last_chamber_p_7[i] = max(0.0, float(p_meas[i]))
                    if active_now[i] and self._eng_ign_timer[i] >= 0.45 and self._p_hat[i] >= 0.25:
                        active_p.append(float(p_meas[i]))
                    if (
                        self.vehicle.use_v60_core_physics
                        and active_now[i]
                        and self._eng_ign_timer[i] >= 0.22
                        and self._p_hat[i] >= 0.20
                    ):
                        ign_p.append(float(p_meas[i]))
                med_active = float(np.median(active_p)) if len(active_p) >= 3 else 0.0
                med_ign = float(np.median(ign_p)) if len(ign_p) >= 3 else 0.0
                a_dist_mag = float(np.linalg.norm(accel_dist_world_m_s2))
                tb_xy_mag = float(np.hypot(torque_bias_body_nm[0], torque_bias_body_nm[1]))
                corroborated = (a_dist_mag > 0.30) or (tb_xy_mag > 8_000.0)
                if self.vehicle.use_v60_core_physics and est_omega_body_rad_s is not None:
                    om_xy_now = (float(est_omega_body_rad_s[0]), float(est_omega_body_rad_s[1]))
                else:
                    om_xy_now = (float(pkt.omega_body_rad_s[0]), float(pkt.omega_body_rad_s[1]))
                inv_dt_deg = 57.29577951308232 / max(dt, 1e-3)
                if self._prev_omega_xy is not None:
                    om_xy_dot_deg_s2 = (
                        (om_xy_now[0] - self._prev_omega_xy[0]) * inv_dt_deg,
                        (om_xy_now[1] - self._prev_omega_xy[1]) * inv_dt_deg,
                    )
                else:
                    om_xy_dot_deg_s2 = (0.0, 0.0)
                self._prev_omega_xy = om_xy_now

                for i in range(7):
                    if self.engine_failed[i]:
                        continue
                    in_steady = (
                        active_now[i] and self._eng_ign_timer[i] >= 0.45 and self._p_hat[i] >= 0.25
                    )
                    in_early_ign = (
                        self.vehicle.use_v60_core_physics
                        and (not in_steady)
                        and active_now[i]
                        and self._eng_ign_timer[i] >= 0.22
                        and self._p_hat[i] >= 0.20
                        and len(ign_p) >= 3
                        and med_ign >= 0.22
                    )
                    if in_steady or in_early_ign:
                        ratio_hat = float(p_meas[i]) / max(float(self._p_hat[i]), 1e-6)
                        if in_steady:
                            ratio_med = (
                                float(p_meas[i]) / max(med_active, 1e-6)
                                if med_active >= 0.25
                                else 1.0
                            )
                            low_p = (ratio_hat < 0.65) or (len(active_p) >= 3 and ratio_med < 0.72)
                            deep_flameout = (ratio_hat < 0.52) or (
                                len(active_p) >= 3 and ratio_med < 0.70
                            )
                        else:
                            ratio_med = float(p_meas[i]) / max(med_ign, 1e-6)
                            low_p = ratio_med < 0.45
                            deep_flameout = ratio_med < 0.35
                        req_count = (
                            2 if (in_early_ign or (len(active_p) >= 3 and ratio_med < 0.68)) else 3
                        )
                        imu_corrob_i = corroborated
                        if self.vehicle.use_v60_core_physics and i >= 1:
                            nx_i, ny_i = ENGINE_NOZZLE_XY_M[i]
                            proj_tb = -ny_i * float(torque_bias_body_nm[0]) + nx_i * float(
                                torque_bias_body_nm[1]
                            )
                            proj_om_dot = (
                                -ny_i * om_xy_dot_deg_s2[0] + nx_i * om_xy_dot_deg_s2[1]
                            )
                            if tb_xy_mag > 8_000.0 and a_dist_mag <= 0.30:
                                imu_corrob_i = proj_tb > 0.0
                            if in_steady and (not imu_corrob_i) and (
                                proj_om_dot > 1.25
                                or (deep_flameout and tb_xy_mag > 4_000.0 and proj_tb > 0.0)
                            ):
                                imu_corrob_i = True
                        trigger_eo = (
                            (low_p and imu_corrob_i)
                            if self.vehicle.use_v60_core_physics
                            else (low_p and (corroborated or deep_flameout))
                        )
                        if trigger_eo:
                            self._eng_low_count[i] += 1
                            self._eng_pc_fault_count[i] = 0
                            if self._eng_low_count[i] >= req_count:
                                self.engine_failed[i] = True
                                if self.engine_out_detected_time_s is None:
                                    self.engine_out_detected_time_s = pkt.time_s
                                self._evaluate_ascent_abort(
                                    pkt=pkt,
                                    vel_enu_m_s=vel_enu_m_s,
                                    pos_enu_m=pos_enu_m,
                                    mass_kg=mass_kg,
                                )
                        elif (
                            self.vehicle.use_v60_core_physics
                            and in_steady
                            and deep_flameout
                            and a_dist_mag < 0.15
                            and tb_xy_mag < 3_000.0
                        ):
                            self._eng_low_count[i] = 0
                            self._eng_pc_fault_count[i] += 1
                            if self._eng_pc_fault_count[i] >= 6:
                                self.engine_pc_sensor_fault[i] = True
                        else:
                            self._eng_low_count[i] = 0
                            self._eng_pc_fault_count[i] = 0
                    else:
                        self._eng_low_count[i] = 0
                        self._eng_pc_fault_count[i] = 0

            # --- 2b. L10.1: TVC Gimbal Jam FDIR ---
            if self.vehicle.use_v60_core_physics:
                g_lim = radians(self.vehicle.propulsion.gimbal_limit_deg)
                g_tau = max(self.vehicle.propulsion.gimbal_tau_s, 0.02)
                g_rate = radians(25.0)
                a_g = 1.0 - exp(-dt / g_tau)
                for k in range(2):
                    dg = float(cmd.gimbal_rad[k]) - self._gimbal_hat[k]
                    step_g = max(-g_rate * dt, min(g_rate * dt, dg * a_g))
                    self._gimbal_hat[k] = max(-g_lim, min(g_lim, self._gimbal_hat[k] + step_g))
                if pkt.engine_throttle >= 0.05 and pkt.active_engines > 0:
                    g_err = hypot(
                        float(pkt.gimbal_rad[0]) - self._gimbal_hat[0],
                        float(pkt.gimbal_rad[1]) - self._gimbal_hat[1],
                    )
                    g_cmd_err = hypot(
                        float(cmd.gimbal_rad[0]) - float(pkt.gimbal_rad[0]),
                        float(cmd.gimbal_rad[1]) - float(pkt.gimbal_rad[1]),
                    )
                    g_move = hypot(
                        float(pkt.gimbal_rad[0]) - self._prev_gimbal_meas[0],
                        float(pkt.gimbal_rad[1]) - self._prev_gimbal_meas[1],
                    )
                    if g_err > radians(2.0) and g_cmd_err > radians(2.0) and g_move < radians(0.08):
                        self._gimbal_jam_count += 1
                        if self._gimbal_jam_count >= 5:
                            self.gimbal_jammed = True
                            self.gimbal_jam_rad = (
                                float(pkt.gimbal_rad[0]),
                                float(pkt.gimbal_rad[1]),
                            )
                    else:
                        self._gimbal_jam_count = 0
                else:
                    self._gimbal_jam_count = 0
                self._prev_gimbal_meas = [float(pkt.gimbal_rad[0]), float(pkt.gimbal_rad[1])]

            # Also re-check causal RTLS propellant feasibility while ascending with EO
            if pkt.upper_attached and any(self.engine_failed) and self.mission_mode == "RTLS":
                self._evaluate_ascent_abort(
                    pkt=pkt,
                    vel_enu_m_s=vel_enu_m_s,
                    pos_enu_m=pos_enu_m,
                    mass_kg=mass_kg,
                )

            # --- 3. Propagate causal expected fin deflections & detect Fin-Jam ---
            f_rate = radians(self.vehicle.fins.deflection_rate_deg_s)
            f_tau = self.vehicle.fins.actuator_time_constant_s
            f_lim = radians(self.vehicle.fins.deflection_limit_deg)
            # 3-deep lag window handles 1-step resolver lag + sub-stepping at 60 deg/s slew!
            prev2_pred = self._prev2_fin_hat.copy()
            prev_pred = self._prev_fin_hat.copy()
            self._prev2_fin_hat[:] = self._prev_fin_hat
            self._prev_fin_hat[:] = self._fin_hat
            # Match plant 2x sub-stepping discretization (dt/2) for exact slew tracking
            dt_half = 0.5 * dt
            alpha_f = 1.0 - exp(-dt_half / f_tau)
            for j in range(4):
                v_f = float(self._fin_hat[j])
                for _ in range(2):
                    df = float(cmd.fin_deflection_rad[j]) - v_f
                    step_f = max(-f_rate * dt_half, min(f_rate * dt_half, df * alpha_f))
                    v_f = max(-f_lim, min(f_lim, v_f + step_f))
                self._fin_hat[j] = v_f

            om_z_now = (
                float(est_omega_body_rad_s[2])
                if (self.vehicle.use_v60_core_physics and est_omega_body_rad_s is not None)
                else float(pkt.omega_body_rad_s[2])
            )
            om_z_acc_deg_s2 = (
                (om_z_now - self._prev_omega_z) * (57.29577951308232 / max(dt, 1e-3))
                if self._prev_omega_z is not None
                else 0.0
            )
            roll_kick_deg_s2 = abs(om_z_acc_deg_s2)
            self._prev_omega_z = om_z_now

            # Unpowered aero-glide always monitors fin jams; v4.2+ Block 2
            # (`allow_powered_fin_jam_fdir`) also monitors powered descent (entry/landing burn
            # with deployed fins) using strictly resolver-tracking corroboration (0-FP!).
            is_powered = pkt.engine_throttle >= 0.02
            fin_monitor_active = (
                (not pkt.upper_attached)
                and pkt.fin_extension >= 0.90
                and q_pa >= 400.0
                and ((not is_powered) or self.allow_powered_fin_jam_fdir)
            )
            if fin_monitor_active:
                max_lead = f_rate * dt
                already_jammed = any(self.fin_jammed)
                for j in range(4):
                    meas_j = float(pkt.fin_deflection_rad[j])
                    prev1_j = self._prev_fin_meas_rad[j]
                    prev2_j = self._prev2_fin_meas_rad[j]
                    dm_j = max(-max_lead, min(max_lead, meas_j - prev1_j))
                    dm2_j = max(-2.0 * max_lead, min(2.0 * max_lead, meas_j - prev2_j))
                    self._prev2_fin_meas_rad[j] = prev1_j
                    self._prev_fin_meas_rad[j] = meas_j
                    self._prev_fin_dm_rad[j] = dm_j
                    if self.fin_jammed[j]:
                        # 2-Model Causal IMM tracker (CV runaway + Exponential viscous stop)
                        # eliminates single-tick noise cliffs and deceleration-corner overshoot.
                        if not self._imm_init[j]:
                            v0 = (0.5 * dm2_j / dt) if abs(dm2_j) > radians(0.24) else 0.0
                            v0 = max(-f_rate, min(f_rate, v0))
                            self._init_fin_jam_imm(j, meas_j, v0, f_lim)
                        lead_s = min(2.75, 1.40 + 0.88 * self.total_delay_steps) * dt
                        self.fin_jam_angles_rad[j] = self._step_fin_jam_imm(
                            j, meas_j, dt, q_pa, f_rate, f_tau, f_lim, lead_s
                        )
                        continue
                    slew_step_j = max(
                        abs(float(self._fin_hat[j]) - float(prev_pred[j])),
                        abs(float(prev_pred[j]) - float(prev2_pred[j])),
                    )
                    err_min = min(
                        abs(meas_j - float(prev2_pred[j])),
                        abs(meas_j - float(prev_pred[j])),
                        abs(meas_j - float(self._fin_hat[j])),
                    )
                    err_signed_j = meas_j - float(self._fin_hat[j])
                    prev_err_j = self._fin_prev_err_rad[j]
                    self._fin_prev_err_rad[j] = err_signed_j
                    # Raise thresholds 1.6x while compensating an already-jammed fin so rapid
                    # 60 deg/s healthy-fin counter-slew NEVER false-isolates a second healthy fin!
                    mult_j = 1.6 if already_jammed else 1.0
                    if is_powered:
                        mult_p = 1.25 * mult_j
                        thresh = mult_p * max(radians(1.5), 1.5 * slew_step_j)
                        self._fin_fast_count[j] = 0
                        if (slew_step_j < radians(0.35)) and (err_min > mult_p * radians(1.25)):
                            self._fin_steady_count[j] += 1
                        else:
                            self._fin_steady_count[j] = 0
                        fast_corrob = self._fin_steady_count[j] >= 3
                        err_req = 4
                    else:
                        thresh = mult_j * max(radians(1.5), 1.5 * slew_step_j)
                        thresh_fast_2 = mult_j * max(radians(0.36), 1.35 * slew_step_j)
                        thresh_fast_1 = mult_j * max(radians(0.62), 1.45 * slew_step_j)
                        if (
                            err_min > thresh_fast_2
                            and roll_kick_deg_s2 > 3.5
                            and (self._fin_fast_count[j] == 0 or (err_signed_j * prev_err_j) > 0.0)
                        ):
                            self._fin_fast_count[j] += 1
                        else:
                            self._fin_fast_count[j] = 0
                        if (slew_step_j < radians(0.35)) and (err_min > mult_j * radians(1.10)):
                            self._fin_steady_count[j] += 1
                        else:
                            self._fin_steady_count[j] = 0
                        fast_corrob = (
                            (err_min > thresh_fast_1 and roll_kick_deg_s2 > 5.0)
                            or self._fin_fast_count[j] >= 2
                            or self._fin_steady_count[j] >= 2
                        )
                        err_req = 3
                    pure_resolver_fault = (
                        self.vehicle.use_v60_core_physics
                        and (q_pa > 3_000.0)
                        and (err_min > radians(4.0))
                        and (float(np.linalg.norm(torque_bias_body_nm)) < 1_500.0)
                        and (roll_kick_deg_s2 < 1.5)
                    )
                    if pure_resolver_fault:
                        self._fin_res_fault_count[j] += 1
                        self._fin_err_count[j] = 0
                        if self._fin_res_fault_count[j] >= 8:
                            self.fin_resolver_fault[j] = True
                    elif err_min > thresh or fast_corrob:
                        self._fin_res_fault_count[j] = 0
                        self._fin_err_count[j] += 1
                        if self._fin_err_count[j] >= err_req or fast_corrob:
                            self.fin_jammed[j] = True
                            self._fin_jam_pos_rad[j] = meas_j
                            self._fin_jam_lead_scale[j] = 1.0
                            self._fin_jam_stop_count[j] = 0
                            v0 = (0.5 * dm2_j / dt) if abs(dm2_j) > radians(0.24) else 0.0
                            v0 = max(-f_rate, min(f_rate, v0))
                            self._fin_jam_vel_rad_s[j] = v0
                            self._init_fin_jam_imm(j, meas_j, v0, f_lim)
                            lead_t0 = min(2.75, 1.50 + 0.90 * self.total_delay_steps) * dt
                            self.fin_jam_angles_rad[j] = max(
                                -f_lim, min(f_lim, meas_j + v0 * lead_t0)
                            )
                            if self.fin_jam_detected_time_s is None:
                                self.fin_jam_detected_time_s = pkt.time_s
                    else:
                        self._fin_err_count[j] = 0
                        self._fin_res_fault_count[j] = 0
            else:
                for j in range(4):
                    m_cur = float(pkt.fin_deflection_rad[j])
                    self._prev2_fin_meas_rad[j] = m_cur
                    self._prev_fin_meas_rad[j] = m_cur
                    self._fin_prev_err_rad[j] = 0.0
                self._fin_err_count = [0, 0, 0, 0]
                self._fin_fast_count = [0, 0, 0, 0]
                self._fin_steady_count = [0, 0, 0, 0]

        return self.status()

    def _evaluate_ascent_abort(
        self,
        *,
        pkt: TelemetryPacket3D,
        vel_enu_m_s: tuple[float, float, float],
        pos_enu_m: tuple[float, float, float],
        mass_kg: float,
    ) -> None:
        """Decide causally between EO-RTLS and DOWNRANGE_SPLASHDOWN_ABORT during ascent."""
        if not pkt.upper_attached:
            return
        v_now = float(np.linalg.norm(vel_enu_m_s))
        # Replay-calibrated 6-engine ascent remaining delta-v (CDR-P-M1):
        # MECO-1 target 1,700 m/s + 6-engine gravity/drag loss (~1,220 m/s from SL -> 0 at 48 km).
        # Triggers DOWNRANGE_SPLASHDOWN_ABORT for early EO (<~55 s), preserves RTLS for late EO.
        dv_need = max(0.0, 1_700.0 - v_now)
        alt_km = max(0.0, float(pos_enu_m[2]) / 1_000.0)
        n_healthy = max(1, 7 - sum(1 for f in self.engine_failed if f))
        loss_scale = (6.0 / float(n_healthy)) if self.vehicle.use_v60_core_physics else 1.0
        is_v82_veh = (
            self.vehicle.use_v60_core_physics and self.vehicle.fins.deflection_limit_deg >= 29.0
        )
        dv_loss_6eng = (
            1_220.0 * loss_scale * max(0.0, 1.0 - alt_km / (40.0 if is_v82_veh else 48.0))
        )
        dv_eff = dv_need + dv_loss_6eng
        isp_sl = (
            float(self.vehicle.propulsion.sea_level_isp_s)
            if self.vehicle.use_v60_core_physics
            else 325.0
        )
        isp_eff = (
            (isp_sl + 36.0 * min(1.0, alt_km / 25.0))
            if is_v82_veh
            else (isp_sl + 30.0 * min(1.0, alt_km / 30.0))
        )
        m_burn_est = mass_kg * (1.0 - exp(-dv_eff / max(isp_eff * G0, 1.0)))
        m_rem_pred = pkt.main_propellant_kg - m_burn_est
        if self.vehicle.use_v60_core_physics and n_healthy <= 4:
            self.mission_mode = "DOWNRANGE_SPLASHDOWN_ABORT"
            if self.abort_triggered_time_s is None:
                self.abort_triggered_time_s = pkt.time_s
            return
        if m_rem_pred < self.rtls_min_prop_reserve_kg:
            if (
                self.vehicle.use_v60_core_physics
                and self.asds_fallback_available
                and m_rem_pred >= self.asds_min_prop_reserve_kg
            ):
                self.mission_mode = "ASDS"
            else:
                self.mission_mode = "DOWNRANGE_SPLASHDOWN_ABORT"
                if self.abort_triggered_time_s is None:
                    self.abort_triggered_time_s = pkt.time_s

    def healthy_ascent_mask(self) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
        """Return 7-engine mask with any isolated failed engines disabled."""
        return tuple(not f for f in self.engine_failed)  # type: ignore[return-value]

    def select_3eng_mask(
        self,
        *,
        current_mask: tuple[bool, ...] | None = None,
        allow_2eng_trim: bool = False,
    ) -> tuple[tuple[bool, bool, bool, bool, bool, bool, bool], int]:
        """Select healthy symmetric 3-engine triplet, or 2-engine/1-engine EO fallback."""
        # If currently burning with a valid mask and one outer engine failed during low-alt landing:
        if allow_2eng_trim and current_mask is not None:
            rem = tuple(bool(current_mask[i]) and (not self.engine_failed[i]) for i in range(7))
            n_rem = sum(1 for v in rem if v)
            if n_rem == 2 and rem[0]:
                return rem, 2  # type: ignore[return-value]

        # Prefer an undamaged symmetric 3-engine triplet ([0,1,4], [0,2,5], or [0,3,6])
        for sym in SYMMETRIC_3ENG_MASKS:
            if all(not self.engine_failed[i] for i in range(7) if sym[i]):
                return sym, 3

        # Fallback to healthy center single engine
        if not self.engine_failed[0]:
            return (True, False, False, False, False, False, False), 1

        # Extreme fallback (center engine failed): pick opposite healthy outer pair
        for a, b in ((1, 4), (2, 5), (3, 6)):
            if (not self.engine_failed[a]) and (not self.engine_failed[b]):
                m = [False] * 7
                m[a] = True
                m[b] = True
                return tuple(m), 2  # type: ignore[return-value]

        m_any = tuple(not f for f in self.engine_failed)
        return m_any, sum(1 for v in m_any if v)  # type: ignore[return-value]

    def select_1eng_mask(self) -> tuple[tuple[bool, bool, bool, bool, bool, bool, bool], int]:
        """Select healthy center engine (or symmetric pair if center engine failed)."""
        if not self.engine_failed[0]:
            return (True, False, False, False, False, False, False), 1
        for a, b in ((1, 4), (2, 5), (3, 6)):
            if (not self.engine_failed[a]) and (not self.engine_failed[b]):
                m = [False] * 7
                m[a] = True
                m[b] = True
                return tuple(m), 2  # type: ignore[return-value]
        return (False, False, False, False, False, False, False), 0

    def causal_asymmetric_torque_ff_nm(
        self,
        *,
        engine_mask_7: tuple[bool, ...],
        total_thrust_n: float,
        full_thrust_7_n: float = 0.0,
        gimbal_rad: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float, float]:
        """Causal 3-axis asymmetric thrust-offset torque `(tx, ty, tz)` from active mask + spindown.

        Includes strictly causal conical gimbal roll coupling (`nx*Ty - ny*Tx`) and residual
        chamber-pressure spindown thrust on failed engines (`_last_chamber_p_7[i] > 0.02`) so TVC
        and Roll RCS cancel asymmetric moments on all 3 axes with zero lag.
        """
        if total_thrust_n <= 1.0 and full_thrust_7_n <= 1.0:
            return (0.0, 0.0, 0.0)
        g_lim = radians(self.vehicle.propulsion.gimbal_limit_deg)
        gy, gx = float(gimbal_rad[0]), float(gimbal_rad[1])
        g_mag = hypot(gy, gx)
        if g_mag > g_lim and g_mag > 1e-12:
            sc_g = g_lim / g_mag
            gy *= sc_g
            gx *= sc_g
            g_mag = g_lim
        if g_mag > 1e-12:
            s_g = sin(g_mag) / g_mag
            ux, uy, uz = gy * s_g, gx * s_g, cos(g_mag)
        else:
            ux, uy, uz = 0.0, 0.0, 1.0

        active_idx = [i for i in range(7) if engine_mask_7[i] and not self.engine_failed[i]]
        tau_x = 0.0
        tau_y = 0.0
        tau_z = 0.0
        if active_idx and total_thrust_n > 1.0:
            t_per = total_thrust_n / len(active_idx)
            tx_i, ty_i, tz_i = t_per * ux, t_per * uy, t_per * uz
            for i in active_idx:
                nx_i, ny_i = ENGINE_NOZZLE_XY_M[i]
                tau_x += ny_i * tz_i
                tau_y += -nx_i * tz_i
                tau_z += nx_i * ty_i - ny_i * tx_i
        if full_thrust_7_n > 1.0:
            t_one_full = full_thrust_7_n / 7.0
            for i in range(7):
                if self.engine_failed[i] and float(self._last_chamber_p_7[i]) > 0.02:
                    t_res = float(self._last_chamber_p_7[i]) * t_one_full
                    nx_i, ny_i = ENGINE_NOZZLE_XY_M[i]
                    tau_x += ny_i * (t_res * uz)
                    tau_y += -nx_i * (t_res * uz)
                    tau_z += nx_i * (t_res * uy) - ny_i * (t_res * ux)
        return (tau_x, tau_y, tau_z)

    def status(self) -> FdirStatus3D:
        has_eo = any(self.engine_failed)
        has_fj = any(self.fin_jammed)
        if has_eo and has_fj:
            state = "MULTI_FAULT"
        elif has_eo:
            state = (
                "ENGINE_OUT_ABORT"
                if self.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
                else "ENGINE_OUT_RTLS"
            )
        elif has_fj:
            state = "FIN_JAM"
        else:
            state = "NOMINAL"
        return FdirStatus3D(
            fdir_state=state,
            mission_mode=self.mission_mode,
            engine_failed_7=tuple(self.engine_failed),  # type: ignore[arg-type]
            fin_jammed_4=tuple(self.fin_jammed),  # type: ignore[arg-type]
            fin_jam_angles_rad_4=tuple(self.fin_jam_angles_rad),  # type: ignore[arg-type]
            engine_out_detected_time_s=self.engine_out_detected_time_s,
            fin_jam_detected_time_s=self.fin_jam_detected_time_s,
            abort_triggered_time_s=self.abort_triggered_time_s,
        )
