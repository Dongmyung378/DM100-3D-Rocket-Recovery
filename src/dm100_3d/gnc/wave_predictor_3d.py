"""Strictly causal 3-harmonic ridge wave predictor for 6DOF ASDS deck landing (v2.3.0).

Pure FSW module — consumes ONLY noisy, delayed RF datalink samples from the barge IMU/GPS
and predicts future 6DOF deck state `(p_hat, v_hat, n_hat, omega_hat, sigma_heave)` over
`tau in [0, 12 s]` for Moving-Deck GFOLD MPC and Vertical Body deck synchronization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import acos, cos, degrees, exp, hypot, sin, sqrt
from typing import Any

import numpy as np

from dm100_3d._backend import get_cpp_backend
from dm100_3d.coords import normalize_quat_wxyz, quat_to_rotmat


@dataclass(frozen=True, slots=True)
class DeckPrediction3D:
    """Predicted 6DOF ASDS deck state at a future target time `target_time_s`."""

    valid: bool
    target_time_s: float
    pos_enu_m: tuple[float, float, float]
    vel_enu_m_s: tuple[float, float, float]
    normal_enu: tuple[float, float, float]
    omega_world_rad_s: tuple[float, float, float]
    sigma_heave_m: float
    sigma_vz_m_s: float
    deck_tilt_deg: float


class CausalWavePredictor3D:
    """Strictly causal 3-harmonic velocity-augmented ridge predictor for ASDS deck motion."""

    BUF_CAP: int = 72
    SAMPLE_INTERVAL_S: float = 0.20
    REFIT_PERIOD_S: float = 0.40

    def __init__(
        self,
        anchor_xy_m: tuple[float, float] = (0.0, 0.0),
        deck_mean_z_m: float = 4.0,
        enable_dp_drift_basis: bool = False,
        use_v82_kinematic_xy: bool = False,
    ) -> None:
        self.anchor_xy_m = (float(anchor_xy_m[0]), float(anchor_xy_m[1]))
        self.deck_mean_z_m = float(deck_mean_z_m)
        self.enable_dp_drift_basis = bool(enable_dp_drift_basis)
        self.use_v82_kinematic_xy = bool(use_v82_kinematic_xy)
        self._cpp: Any | None = None
        cpp = get_cpp_backend()
        if cpp is not None and hasattr(cpp, "CausalWavePredictor3DCpp"):
            self._cpp = cpp.CausalWavePredictor3DCpp(
                self.anchor_xy_m,
                self.deck_mean_z_m,
                self.enable_dp_drift_basis,
                self.use_v82_kinematic_xy,
            )

        self._buf: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=self.BUF_CAP
        )
        self._latest: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._last_buf_t: float = -1e9
        self._last_fit_t: float = -1e9
        self._fit_valid: bool = False
        self._t_ref: float = 0.0
        self._omegas: tuple[float, float, float] = (0.62, 0.78, 0.97)
        self._theta: np.ndarray = np.zeros((5, 7), dtype=np.float64)
        self._theta_xy_dp: np.ndarray = np.zeros((2, 8), dtype=np.float64)
        self._kin_xy: np.ndarray = np.zeros((2, 3), dtype=np.float64)
        self._kin_xy_valid: bool = False
        self._kin_om: np.ndarray = np.zeros((2, 3), dtype=np.float64)
        self._t_ref_om: float = 0.0
        self._last_fit_om_t: float = -1e9
        self._kin_om_valid: bool = False
        self._fit_rms_z: float = 0.15
        self._fit_rms_vz: float = 0.15

    def reset(
        self,
        anchor_xy_m: tuple[float, float] | None = None,
        deck_mean_z_m: float | None = None,
        enable_dp_drift_basis: bool | None = None,
        use_v82_kinematic_xy: bool | None = None,
    ) -> None:
        if anchor_xy_m is not None:
            self.anchor_xy_m = (float(anchor_xy_m[0]), float(anchor_xy_m[1]))
        if deck_mean_z_m is not None:
            self.deck_mean_z_m = float(deck_mean_z_m)
        if enable_dp_drift_basis is not None:
            self.enable_dp_drift_basis = bool(enable_dp_drift_basis)
        if use_v82_kinematic_xy is not None:
            self.use_v82_kinematic_xy = bool(use_v82_kinematic_xy)
        if self._cpp is not None:
            self._cpp.reset(
                self.anchor_xy_m,
                self.deck_mean_z_m,
                self.enable_dp_drift_basis,
                self.use_v82_kinematic_xy,
            )
        self._buf.clear()
        self._latest = None
        self._last_buf_t = -1e9
        self._last_fit_t = -1e9
        self._fit_valid = False
        self._theta[:] = 0.0
        self._theta_xy_dp[:] = 0.0
        self._kin_xy[:] = 0.0
        self._kin_xy_valid = False
        self._kin_om[:] = 0.0
        self._t_ref_om = 0.0
        self._last_fit_om_t = -1e9
        self._kin_om_valid = False
        self._fit_rms_z = 0.15
        self._fit_rms_vz = 0.15

    def observe(
        self,
        t_meas_s: float,
        pos_enu_m: tuple[float, float, float],
        vel_enu_m_s: tuple[float, float, float],
        quat_wxyz: tuple[float, float, float, float],
        omega_world_rad_s: tuple[float, float, float],
    ) -> None:
        t = float(t_meas_s)
        if self._cpp is not None and get_cpp_backend() is not None:
            self._cpp.observe(t, pos_enu_m, vel_enu_m_s, quat_wxyz, omega_world_rad_s)
            return
        r_wb = quat_to_rotmat(normalize_quat_wxyz(quat_wxyz, canonical=True))
        n_enu = np.array([r_wb[0, 2], r_wb[1, 2], r_wb[2, 2]], dtype=np.float64)
        smp = (
            t,
            np.asarray(pos_enu_m, dtype=np.float64).reshape(3),
            np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3),
            n_enu,
            np.asarray(omega_world_rad_s, dtype=np.float64).reshape(3),
        )
        self._latest = smp
        if not self._buf or t >= self._last_buf_t + self.SAMPLE_INTERVAL_S - 1e-6:
            self._buf.append(smp)
            self._last_buf_t = t
        if len(self._buf) >= 20 and (
            t >= self._last_fit_t + self.REFIT_PERIOD_S - 1e-6 or not self._fit_valid
        ):
            self._refit_harmonics()
            self._last_fit_t = t
        if (
            self.use_v82_kinematic_xy
            and len(self._buf) >= 6
            and (t >= self._last_fit_om_t + self.SAMPLE_INTERVAL_S - 1e-6 or not self._kin_om_valid)
        ):
            self._refit_kin_om()
            self._last_fit_om_t = t

    def _eval_basis(self, tau: float) -> tuple[np.ndarray, np.ndarray]:
        phi = np.empty(7, dtype=np.float64)
        dphi = np.empty(7, dtype=np.float64)
        phi[0] = 1.0
        dphi[0] = 0.0
        for k, w in enumerate(self._omegas):
            c = cos(w * tau)
            s = sin(w * tau)
            phi[1 + 2 * k] = c
            phi[2 + 2 * k] = s
            dphi[1 + 2 * k] = -w * s
            dphi[2 + 2 * k] = w * c
        return phi, dphi

    def _refit_harmonics(self) -> None:
        n = len(self._buf)
        if n < 20:
            return
        self._t_ref = self._buf[-1][0]
        mean_vz = sum(float(s[2][2]) for s in self._buf) / float(n)

        best_w = 0.7853981633974483
        best_pow = -1.0
        for b in range(18):
            w = 0.46 + (1.45 - 0.46) * (float(b) / 17.0)
            re_z = im_z = re_n = im_n = 0.0
            for s in self._buf:
                tau = s[0] - self._t_ref
                c, sn = cos(w * tau), sin(w * tau)
                vz = float(s[2][2]) - mean_vz
                re_z += vz * c
                im_z += vz * sn
                nsig = 8.0 * (float(s[3][0]) + float(s[3][1]))
                re_n += nsig * c
                im_n += nsig * sn
            pwr = (re_z * re_z + im_z * im_z) + 0.35 * (re_n * re_n + im_n * im_n)
            if pwr > best_pow:
                best_pow = pwr
                best_w = w

        self._omegas = (
            max(0.38, min(1.35, 0.80 * best_w)),
            max(0.46, min(1.45, best_w)),
            max(0.56, min(1.85, 1.24 * best_w)),
        )

        ata_pv = np.zeros((7, 7), dtype=np.float64)
        ata_pos = np.zeros((7, 7), dtype=np.float64)
        atb = np.zeros((5, 7), dtype=np.float64)
        k_vel = 1.6
        ax0, ay0 = self.anchor_xy_m
        mz = self.deck_mean_z_m

        for s in self._buf:
            tau = s[0] - self._t_ref
            wt = exp(tau / 14.0)
            phi, dphi = self._eval_basis(tau)
            wp = wt * phi
            wv = wt * k_vel * dphi
            p, v, nrm, om = s[1], s[2], s[3], s[4]
            atb[0] += wp * (p[0] - ax0) + wv * v[0]
            atb[1] += wp * (p[1] - ay0) + wv * v[1]
            atb[2] += wp * (p[2] - mz) + wv * v[2]
            atb[3] += wp * nrm[0] + 0.5 * wv * (om[1] * nrm[2])
            atb[4] += wp * nrm[1] + 0.5 * wv * (-om[0] * nrm[2])
            pp = np.outer(wp, phi)
            vv = np.outer(wv, dphi)
            ata_pv += pp + vv
            ata_pos += pp + 0.5 * vv

        reg = np.array([1e-4, 2.5e-2, 2.5e-2, 2.5e-2, 2.5e-2, 2.5e-2, 2.5e-2], dtype=np.float64)
        ata_pv += np.diag(reg)
        ata_pos += np.diag(reg)

        try:
            for ch in range(3):
                self._theta[ch] = np.linalg.solve(ata_pv, atb[ch])
            for ch in range(3, 5):
                self._theta[ch] = np.linalg.solve(ata_pos, atb[ch])
            if self.enable_dp_drift_basis:
                ata_dp = np.zeros((8, 8), dtype=np.float64)
                atb_dp = np.zeros((2, 8), dtype=np.float64)
                for s in self._buf:
                    tau = s[0] - self._t_ref
                    wt = exp(tau / 14.0)
                    phi7, dphi7 = self._eval_basis(tau)
                    phi8 = np.empty(8, dtype=np.float64)
                    dphi8 = np.empty(8, dtype=np.float64)
                    phi8[:7] = phi7
                    phi8[7] = tau
                    dphi8[:7] = dphi7
                    dphi8[7] = 1.0
                    wp = wt * phi8
                    wv = wt * 1.6 * dphi8
                    p, v = s[1], s[2]
                    atb_dp[0] += wp * (p[0] - ax0) + wv * v[0]
                    atb_dp[1] += wp * (p[1] - ay0) + wv * v[1]
                    ata_dp += np.outer(wp, phi8) + np.outer(wv, dphi8)
                reg8 = np.array([1e-4, 2.5e-2, 2.5e-2, 2.5e-2, 2.5e-2, 2.5e-2, 2.5e-2, 0.05])
                ata_dp += np.diag(reg8)
                try:
                    self._theta_xy_dp[0] = np.linalg.solve(ata_dp, atb_dp[0])
                    self._theta_xy_dp[1] = np.linalg.solve(ata_dp, atb_dp[1])
                except np.linalg.LinAlgError:
                    self._theta_xy_dp[:, :7] = self._theta[:2, :]
                    self._theta_xy_dp[:, 7] = 0.0
            if self.use_v82_kinematic_xy:
                ata_k = np.zeros((3, 3), dtype=np.float64)
                atb_k = np.zeros((2, 3), dtype=np.float64)
                n_win_k = 0
                for s in self._buf:
                    ts = s[0] - self._t_ref
                    if ts < -6.05:
                        continue
                    n_win_k += 1
                    w_k = exp(ts / 3.5)
                    wv_k = 2.0 * w_k
                    ap_k = np.array([1.0, ts, 0.5 * ts * ts], dtype=np.float64)
                    av_k = np.array([0.0, 1.0, ts], dtype=np.float64)
                    p, v = s[1], s[2]
                    atb_k[0] += w_k * ap_k * (p[0] - ax0) + wv_k * av_k * v[0]
                    atb_k[1] += w_k * ap_k * (p[1] - ay0) + wv_k * av_k * v[1]
                    ata_k += w_k * np.outer(ap_k, ap_k) + wv_k * np.outer(av_k, av_k)
                if n_win_k >= 6:
                    ata_k[0, 0] += 1e-6
                    ata_k[1, 1] += 1e-4
                    ata_k[2, 2] += 2e-2
                    try:
                        for ch in range(2):
                            c_k = np.linalg.solve(ata_k, atb_k[ch])
                            c_k[2] = max(-0.15, min(0.15, float(c_k[2])))
                            self._kin_xy[ch] = c_k
                        self._kin_xy_valid = True
                    except np.linalg.LinAlgError:
                        self._kin_xy_valid = False
                else:
                    self._kin_xy_valid = False
            self._fit_valid = True
        except np.linalg.LinAlgError:
            self._fit_valid = False
            return

        se_z = se_vz = 0.0
        for s in self._buf:
            tau = s[0] - self._t_ref
            phi, dphi = self._eval_basis(tau)
            zh = float(self._theta[2] @ phi)
            vzh = float(self._theta[2] @ dphi)
            ez = (float(s[1][2]) - mz) - zh
            evz = float(s[2][2]) - vzh
            se_z += ez * ez
            se_vz += evz * evz
        self._fit_rms_z = max(0.03, sqrt(se_z / float(n)))
        self._fit_rms_vz = max(0.03, sqrt(se_vz / float(n)))

    def _refit_kin_om(self) -> None:
        if len(self._buf) < 6:
            self._kin_om_valid = False
            return
        self._t_ref_om = self._buf[-1][0]
        ata_o = np.zeros((3, 3), dtype=np.float64)
        atb_o = np.zeros((2, 3), dtype=np.float64)
        n_win_o = 0
        for s in self._buf:
            ts = s[0] - self._t_ref_om
            if ts < -2.45:
                continue
            n_win_o += 1
            w_o = exp(ts / 1.2)
            ao = np.array([1.0, ts, 0.5 * ts * ts], dtype=np.float64)
            om = s[4]
            atb_o[0] += w_o * ao * om[0]
            atb_o[1] += w_o * ao * om[1]
            ata_o += w_o * np.outer(ao, ao)
        if n_win_o >= 6:
            ata_o[0, 0] += 1e-6
            ata_o[1, 1] += 1e-4
            ata_o[2, 2] += 1e-2
            try:
                for ch in range(2):
                    co = np.linalg.solve(ata_o, atb_o[ch])
                    co[2] = max(-0.12, min(0.12, float(co[2])))
                    self._kin_om[ch] = co
                self._kin_om_valid = True
            except np.linalg.LinAlgError:
                self._kin_om_valid = False
        else:
            self._kin_om_valid = False

    def predict(self, target_time_s: float) -> DeckPrediction3D:
        t = float(target_time_s)
        if self._cpp is not None and get_cpp_backend() is not None:
            r = self._cpp.predict_tuple(t)
            return DeckPrediction3D(
                valid=bool(r[0]),
                target_time_s=t,
                pos_enu_m=tuple(r[1]),
                vel_enu_m_s=tuple(r[2]),
                normal_enu=tuple(r[3]),
                omega_world_rad_s=tuple(r[4]),
                sigma_heave_m=float(r[5]),
                sigma_vz_m_s=float(r[6]),
                deck_tilt_deg=float(r[7]),
            )

        if self._latest is None:
            return DeckPrediction3D(
                valid=False,
                target_time_s=t,
                pos_enu_m=(self.anchor_xy_m[0], self.anchor_xy_m[1], self.deck_mean_z_m),
                vel_enu_m_s=(0.0, 0.0, 0.0),
                normal_enu=(0.0, 0.0, 1.0),
                omega_world_rad_s=(0.0, 0.0, 0.0),
                sigma_heave_m=0.25,
                sigma_vz_m_s=0.20,
                deck_tilt_deg=0.0,
            )

        t_l, p_l, v_l, n_l, om_l = self._latest
        tau_l = t - t_l
        if not self._fit_valid:
            decay = exp(-max(0.0, tau_l) / 2.5)
            t_eff = max(-0.5, min(4.0, tau_l)) * decay
            p_hat = p_l + v_l * t_eff
            v_hat = v_l * decay
            om_hat = om_l * decay
            nz = max(-1.0, min(1.0, float(n_l[2])))
            return DeckPrediction3D(
                valid=True,
                target_time_s=t,
                pos_enu_m=(float(p_hat[0]), float(p_hat[1]), float(p_hat[2])),
                vel_enu_m_s=(float(v_hat[0]), float(v_hat[1]), float(v_hat[2])),
                normal_enu=(float(n_l[0]), float(n_l[1]), float(n_l[2])),
                omega_world_rad_s=(float(om_hat[0]), float(om_hat[1]), float(om_hat[2])),
                sigma_heave_m=0.25 + 0.12 * abs(tau_l),
                sigma_vz_m_s=0.20 + 0.08 * abs(tau_l),
                deck_tilt_deg=degrees(acos(nz)),
            )

        tau = t - self._t_ref
        env = exp(-(tau - 2.5) / 8.5) if tau > 2.5 else 1.0
        phi, dphi = self._eval_basis(tau)
        vals = [
            float(self._theta[ch, 0] + env * float(self._theta[ch, 1:] @ phi[1:]))
            for ch in range(5)
        ]
        dvals = [float(env * float(self._theta[ch, 1:] @ dphi[1:])) for ch in range(5)]
        if self.use_v82_kinematic_xy and self._kin_xy_valid:
            tau_p = max(0.0, tau)
            ev_k = exp(-tau_p / 18.0)
            ea_k = exp(-tau_p / 8.0)
            tv_k = tau * ev_k
            ta_k = tau * ea_k
            for ch in range(2):
                ck = self._kin_xy[ch]
                vals[ch] = float(ck[0] + ck[1] * tv_k + 0.5 * ck[2] * ta_k * ta_k)
                dvals[ch] = float(ck[1] * ev_k + ck[2] * ta_k)
        elif self.enable_dp_drift_basis:
            env_dp = exp(-tau / 16.0) if tau > 0.0 else 1.0
            for ch in range(2):
                th8 = self._theta_xy_dp[ch]
                vals[ch] = float(th8[0] + (tau * env_dp) * th8[7] + env * float(th8[1:7] @ phi[1:]))
                dvals[ch] = float(env_dp * th8[7] + env * float(th8[1:7] @ dphi[1:]))
        dx, dy, dz, nx, ny = vals
        vx, vy, vz, dnx, dny = dvals

        nxy = hypot(nx, ny)
        max_sin = 0.20791169081775934  # sin(12 deg)
        if nxy > max_sin and nxy > 1e-12:
            sc = max_sin / nxy
            nx *= sc
            ny *= sc
        nz = sqrt(max(1e-6, 1.0 - nx * nx - ny * ny))
        om_x, om_y, om_z = -dny / nz, dnx / nz, float(om_l[2]) * env
        if self.use_v82_kinematic_xy and self._kin_om_valid:
            tau_om = t - self._t_ref_om
            if -0.60 <= tau_om <= 1.20:
                om_k0 = float(
                    self._kin_om[0, 0]
                    + self._kin_om[0, 1] * tau_om
                    + 0.5 * self._kin_om[0, 2] * tau_om * tau_om
                )
                om_k1 = float(
                    self._kin_om[1, 0]
                    + self._kin_om[1, 1] * tau_om
                    + 0.5 * self._kin_om[1, 2] * tau_om * tau_om
                )
                u_ko = max(0.0, min(1.0, (tau_om - 0.60) / 0.60))
                w_ko = 1.0 - u_ko * u_ko * (3.0 - 2.0 * u_ko)
                om_x = w_ko * om_k0 + (1.0 - w_ko) * om_x
                om_y = w_ko * om_k1 + (1.0 - w_ko) * om_y
        om_hat = (om_x, om_y, om_z)
        h_pos = max(0.0, tau_l)
        sig_z = sqrt(self._fit_rms_z**2 + (0.06 * self._fit_rms_vz * h_pos) ** 2)
        sig_vz = sqrt(self._fit_rms_vz**2 + (0.04 * self._fit_rms_vz * h_pos) ** 2)
        return DeckPrediction3D(
            valid=True,
            target_time_s=t,
            pos_enu_m=(self.anchor_xy_m[0] + dx, self.anchor_xy_m[1] + dy, self.deck_mean_z_m + dz),
            vel_enu_m_s=(vx, vy, vz),
            normal_enu=(nx, ny, nz),
            omega_world_rad_s=om_hat,
            sigma_heave_m=sig_z,
            sigma_vz_m_s=sig_vz,
            deck_tilt_deg=degrees(acos(max(-1.0, min(1.0, nz)))),
        )
