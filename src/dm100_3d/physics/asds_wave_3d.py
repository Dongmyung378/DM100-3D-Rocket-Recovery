"""JONSWAP irregular ocean wave spectrum & 6DOF ASDS barge hydrodynamics (v2.3.0).

Models a Marmac-304 class Autonomous Spaceport Drone Ship (90 m x 52 m, freeboard 4.0 m)
under Sea States 2-5 with linear 2nd-order hydrodynamic RAOs and hull diffraction averaging.
Provides bit-exact deterministic SplitMix64 phases across Python and C++20 (`asds_wave.hpp`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import acos, atan2, cos, degrees, exp, log, pi, radians, sin, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import G0
from dm100_3d.coords import axis_angle_to_quat_wxyz, normalize_quat_wxyz, quat_multiply_wxyz

_MASK64 = (1 << 64) - 1


def _splitmix64_step(state: int) -> tuple[int, float]:
    """Deterministic SplitMix64 step -> (next_state, uniform in [0, 1))."""
    s = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return s, float(z >> 11) * (1.0 / 9007199254740992.0)


def _sinc_unnorm(x: float) -> float:
    if abs(x) < 1e-8:
        return 1.0 - (x * x) / 6.0
    return sin(x) / x


def _eval_rao_2nd_order(omega: float, omega_n: float, zeta: float) -> tuple[float, float]:
    r = omega / max(omega_n, 1e-6)
    re = 1.0 - r * r
    im = 2.0 * zeta * r
    denom = re * re + im * im
    mag = 1.0 / sqrt(max(denom, 1e-12))
    phase = -atan2(im, re)
    return mag, phase


# Standard WMO Sea State presets: (Hs [m], Tp [s])
SEA_STATE_PRESETS: dict[int, tuple[float, float]] = {
    0: (0.0, 8.0),
    1: (0.10, 4.5),
    2: (0.50, 6.0),
    3: (1.25, 8.0),
    4: (2.50, 10.0),
    5: (3.75, 11.5),
}


@dataclass(frozen=True, slots=True)
class AsdsWaveConfig3D:
    """JONSWAP ocean spectrum & Marmac-304 6DOF barge geometry specification."""

    enabled: bool = False
    sea_state: int = 3
    hs_m: float = 1.25
    tp_s: float = 8.0
    gamma: float = 3.3
    wave_heading_deg: float = 35.0
    barge_heading_deg: float = 0.0
    anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0)
    deck_mean_z_m: float = 4.0
    deck_half_x_m: float = 45.0
    deck_half_y_m: float = 26.0
    deck_half_thickness_m: float = 1.75
    seed: int = 23001
    rao_scale: float = 1.0
    # v3.1.0 opt-in realistic ocean & barge DP extensions (0.0 == bit-exact v2.3.0)
    directional_spread_deg: float = 0.0
    dp_drift_amp_m: float = 0.0
    dp_drift_period_s: float = 65.0
    # v6.0.0 L13.2: 4.0 m freeboard lever-arm kinematics & dynamic yaw rotation
    freeboard_z_m: float = 0.0
    use_dynamic_yaw: bool = False

    @classmethod
    def from_sea_state(
        cls,
        sea_state: int,
        *,
        wave_heading_deg: float = 35.0,
        barge_heading_deg: float = 0.0,
        anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        seed: int = 23001,
        hs_m: float | None = None,
        tp_s: float | None = None,
        gamma: float = 3.3,
        rao_scale: float = 1.0,
        directional_spread_deg: float = 0.0,
        dp_drift_amp_m: float = 0.0,
        dp_drift_period_s: float = 65.0,
        freeboard_z_m: float = 0.0,
        use_dynamic_yaw: bool = False,
    ) -> AsdsWaveConfig3D:
        hs_def, tp_def = SEA_STATE_PRESETS.get(int(sea_state), (1.25, 8.0))
        return cls(
            enabled=True,
            sea_state=int(sea_state),
            hs_m=hs_def if hs_m is None else float(hs_m),
            tp_s=tp_def if tp_s is None else float(tp_s),
            gamma=float(gamma),
            wave_heading_deg=float(wave_heading_deg),
            barge_heading_deg=float(barge_heading_deg),
            anchor_xy_m=(float(anchor_xy_m[0]), float(anchor_xy_m[1])),
            seed=int(seed),
            rao_scale=float(rao_scale),
            directional_spread_deg=float(directional_spread_deg),
            dp_drift_amp_m=float(dp_drift_amp_m),
            dp_drift_period_s=float(dp_drift_period_s),
            freeboard_z_m=float(freeboard_z_m),
            use_dynamic_yaw=bool(use_dynamic_yaw),
        )


@dataclass(frozen=True, slots=True)
class DeckState3D:
    """Instantaneous 6DOF kinematic & dynamic state of the ASDS barge top-deck center."""

    time_s: float
    pos_enu_m: tuple[float, float, float]
    vel_enu_m_s: tuple[float, float, float]
    accel_enu_m_s2: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    omega_world_rad_s: tuple[float, float, float]
    alpha_world_rad_s2: tuple[float, float, float]
    normal_enu: tuple[float, float, float]
    rot_wb: NDArray[np.float64]
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    heave_m: float
    tilt_deg: float


class AsdsWaveModel3D:
    """Analytical 24-component JONSWAP wave & 6DOF RAO barge motion evaluator."""

    NUM_COMP: int = 24

    def __init__(self, config: AsdsWaveConfig3D) -> None:
        self.cfg = config
        self._cpp_model: Any | None = None
        cpp = get_cpp_backend()
        if cpp is not None and hasattr(cpp, "AsdsWaveModelCpp"):
            self._cpp_model = cpp.AsdsWaveModelCpp(
                bool(config.enabled),
                int(config.sea_state),
                float(config.hs_m),
                float(config.tp_s),
                float(config.gamma),
                float(config.wave_heading_deg),
                float(config.barge_heading_deg),
                (float(config.anchor_xy_m[0]), float(config.anchor_xy_m[1])),
                float(config.deck_mean_z_m),
                float(config.deck_half_x_m),
                float(config.deck_half_y_m),
                float(config.deck_half_thickness_m),
                int(config.seed),
                float(config.rao_scale),
                float(config.directional_spread_deg),
                float(config.dp_drift_amp_m),
                float(config.dp_drift_period_s),
                float(config.freeboard_z_m),
                bool(config.use_dynamic_yaw),
            )

        b_rad = radians(config.barge_heading_deg)
        w_rad = radians(config.wave_heading_deg)
        self._cos_barge = cos(b_rad)
        self._sin_barge = sin(b_rad)
        self._cos_wave = cos(w_rad)
        self._sin_wave = sin(w_rad)

        rel_rad = w_rad - b_rad
        cos_rel = cos(rel_rad)
        sin_rel = sin(rel_rad)

        if float(config.dp_drift_amp_m) > 0.0:
            dp_rng = (int(config.seed) & _MASK64) ^ 0xA5D5202631000002
            dp_rng, u_dpx = _splitmix64_step(dp_rng)
            dp_rng, u_dpy = _splitmix64_step(dp_rng)
            self._dp_ph_x = 2.0 * pi * u_dpx
            self._dp_ph_y = 2.0 * pi * u_dpy
            t_dp = max(15.0, float(config.dp_drift_period_s))
            self._dp_w_x = (2.0 * pi) / t_dp
            self._dp_w_y = (2.0 * pi) / (1.37 * t_dp)
            self._dp_amp_x = float(config.dp_drift_amp_m)
            self._dp_amp_y = 0.85 * float(config.dp_drift_amp_m)
        else:
            self._dp_ph_x = 0.0
            self._dp_ph_y = 0.0
            self._dp_w_x = 0.0
            self._dp_w_y = 0.0
            self._dp_amp_x = 0.0
            self._dp_amp_y = 0.0

        hs = max(0.0, float(config.hs_m))
        tp = max(2.0, float(config.tp_s))
        fp = 1.0 / tp
        gamma = max(1.0, float(config.gamma))

        rng_state = (int(config.seed) & _MASK64) ^ 0xA5D5202600000001
        f_min = 0.45 * fp
        f_max = 2.80 * fp
        df_nom = (f_max - f_min) / float(self.NUM_COMP)

        freqs: list[float] = []
        raw_e: list[float] = []
        sum_e = 0.0
        for i in range(self.NUM_COMP):
            rng_state, u01 = _splitmix64_step(rng_state)
            jitter = (u01 - 0.5) * 0.40 * df_nom
            f = f_min + (float(i) + 0.5) * df_nom + jitter
            freqs.append(f)
            sigma = 0.07 if f <= fp else 0.09
            u = (f - fp) / (sigma * fp)
            r_peak = exp(-0.5 * u * u)
            pm = (f**-5.0) * exp(-1.25 * ((fp / f) ** 4.0))
            s_f = pm * (gamma**r_peak)
            e_i = s_f * df_nom
            raw_e.append(e_i)
            sum_e += e_i

        target_m0 = (hs / 4.0) ** 2
        norm_scale = (target_m0 / sum_e) if (sum_e > 1e-30 and hs > 0.0) else 0.0

        wn_heave = (2.0 * pi) / 7.5
        wn_roll = (2.0 * pi) / 9.5
        wn_pitch = (2.0 * pi) / 7.0
        length = 2.0 * float(config.deck_half_x_m)
        beam = 2.0 * float(config.deck_half_y_m)

        dir_rng = (int(config.seed) & _MASK64) ^ 0xA5D5202631000001
        spread_rad = (
            radians(float(config.directional_spread_deg))
            if float(config.directional_spread_deg) > 0.0
            else 0.0
        )

        self.omega: list[float] = []
        self.wavenumber: list[float] = []
        self.amp_wave: list[float] = []
        self.phase_wave: list[float] = []
        self._cos_wave_i: list[float] = []
        self._sin_wave_i: list[float] = []
        self._a_surge: list[float] = []
        self._ph_surge: list[float] = []
        self._a_sway: list[float] = []
        self._ph_sway: list[float] = []
        self._a_heave: list[float] = []
        self._ph_heave: list[float] = []
        self._a_roll: list[float] = []
        self._ph_roll: list[float] = []
        self._a_pitch: list[float] = []
        self._ph_pitch: list[float] = []
        self._a_yaw: list[float] = []
        self._ph_yaw: list[float] = []

        for i in range(self.NUM_COMP):
            w = 2.0 * pi * freqs[i]
            k = (w * w) / G0
            a = sqrt(2.0 * raw_e[i] * norm_scale)
            rng_state, u_ph = _splitmix64_step(rng_state)
            ph = 2.0 * pi * u_ph

            self.omega.append(w)
            self.wavenumber.append(k)
            self.amp_wave.append(a)
            self.phase_wave.append(ph)

            if spread_rad > 0.0:
                dir_rng, u1 = _splitmix64_step(dir_rng)
                dir_rng, u2 = _splitmix64_step(dir_rng)
                dir_rng, u3 = _splitmix64_step(dir_rng)
                d_th = max(-0.5 * pi, min(0.5 * pi, spread_rad * (2.0 * (u1 + u2 + u3 - 1.5))))
                w_rad_i = w_rad + d_th
                self._cos_wave_i.append(cos(w_rad_i))
                self._sin_wave_i.append(sin(w_rad_i))
                rel_i = w_rad_i - b_rad
                cos_rel_i = cos(rel_i)
                sin_rel_i = sin(rel_i)
            else:
                self._cos_wave_i.append(self._cos_wave)
                self._sin_wave_i.append(self._sin_wave)
                cos_rel_i = cos_rel
                sin_rel_i = sin_rel

            kx = k * cos_rel_i
            ky = k * sin_rel_i
            diff_x = _sinc_unnorm(0.5 * kx * length)
            diff_y = _sinc_unnorm(0.5 * ky * beam)
            diff_heave = abs(diff_x * diff_y)

            mag_h, ph_h = _eval_rao_2nd_order(w, wn_heave, 0.42)
            self._a_heave.append(config.rao_scale * a * min(1.05, mag_h * diff_heave))
            self._ph_heave.append(ph + ph_h)

            ka = k * a
            mag_r, ph_r = _eval_rao_2nd_order(w, wn_roll, 0.30)
            diff_roll = abs(diff_x) * abs(_sinc_unnorm(0.35 * ky * beam))
            self._a_roll.append(
                config.rao_scale * 0.58 * ka * sin_rel_i * min(1.45, mag_r * diff_roll)
            )
            self._ph_roll.append(ph + ph_r + 0.5 * pi)

            mag_p, ph_p = _eval_rao_2nd_order(w, wn_pitch, 0.35)
            diff_pitch = abs(diff_y) * abs(_sinc_unnorm(0.35 * kx * length))
            self._a_pitch.append(
                -config.rao_scale * 0.42 * ka * cos_rel_i * min(1.25, mag_p * diff_pitch)
            )
            self._ph_pitch.append(ph + ph_p + 0.5 * pi)

            surge_att = 0.30 * diff_heave / (1.0 + 0.12 * w * w)
            self._a_surge.append(config.rao_scale * a * cos_rel_i * surge_att)
            self._ph_surge.append(ph - 0.5 * pi)

            sway_att = 0.36 * diff_heave / (1.0 + 0.12 * w * w)
            self._a_sway.append(config.rao_scale * a * sin_rel_i * sway_att)
            self._ph_sway.append(ph - 0.5 * pi)

            self._a_yaw.append(config.rao_scale * 0.08 * ka * sin_rel_i * cos_rel_i * diff_heave)
            self._ph_yaw.append(ph + 0.25 * pi)

        # v8.2 T1.1: Precompute exact cos/sin phasor tables mirroring C++20 `asds_wave.hpp`
        self._act_omega: list[float] = []
        self._act_omega2: list[float] = []
        self._ac_surge: list[float] = []
        self._as_surge: list[float] = []
        self._ac_sway: list[float] = []
        self._as_sway: list[float] = []
        self._ac_heave: list[float] = []
        self._as_heave: list[float] = []
        self._ac_roll: list[float] = []
        self._as_roll: list[float] = []
        self._ac_pitch: list[float] = []
        self._as_pitch: list[float] = []
        self._ac_yaw: list[float] = []
        self._as_yaw: list[float] = []
        for i in range(self.NUM_COMP):
            if not (
                self.amp_wave[i] > 0.0
                or self._a_surge[i] != 0.0
                or self._a_sway[i] != 0.0
                or self._a_heave[i] != 0.0
                or self._a_roll[i] != 0.0
                or self._a_pitch[i] != 0.0
                or self._a_yaw[i] != 0.0
            ):
                continue
            w_i = self.omega[i]
            self._act_omega.append(w_i)
            self._act_omega2.append(w_i * w_i)
            self._ac_surge.append(self._a_surge[i] * cos(self._ph_surge[i]))
            self._as_surge.append(self._a_surge[i] * sin(self._ph_surge[i]))
            self._ac_sway.append(self._a_sway[i] * cos(self._ph_sway[i]))
            self._as_sway.append(self._a_sway[i] * sin(self._ph_sway[i]))
            self._ac_heave.append(self._a_heave[i] * cos(self._ph_heave[i]))
            self._as_heave.append(self._a_heave[i] * sin(self._ph_heave[i]))
            self._ac_roll.append(self._a_roll[i] * cos(self._ph_roll[i]))
            self._as_roll.append(self._a_roll[i] * sin(self._ph_roll[i]))
            self._ac_pitch.append(self._a_pitch[i] * cos(self._ph_pitch[i]))
            self._as_pitch.append(self._a_pitch[i] * sin(self._ph_pitch[i]))
            self._ac_yaw.append(self._a_yaw[i] * cos(self._ph_yaw[i]))
            self._as_yaw.append(self._a_yaw[i] * sin(self._ph_yaw[i]))

    def wave_elevation_at(self, x_enu_m: float, y_enu_m: float, t_s: float) -> float:
        """Evaluate free-surface wave elevation [m] at (x, y, t)."""
        if self._cpp_model is not None and get_cpp_backend() is not None:
            return float(
                self._cpp_model.wave_elevation_at(float(x_enu_m), float(y_enu_m), float(t_s))
            )
        if not self.cfg.enabled or self.cfg.hs_m <= 0.0:
            return 0.0
        dx = float(x_enu_m) - self.cfg.anchor_xy_m[0]
        dy = float(y_enu_m) - self.cfg.anchor_xy_m[1]
        eta = 0.0
        for i in range(self.NUM_COMP):
            proj = dx * self._cos_wave_i[i] + dy * self._sin_wave_i[i]
            eta += self.amp_wave[i] * cos(
                self.omega[i] * float(t_s) - self.wavenumber[i] * proj + self.phase_wave[i]
            )
        return eta

    def evaluate(self, t_s: float) -> DeckState3D:
        """Evaluate exact 6DOF barge top-deck position, velocity, accel, attitude, and rates."""
        t = float(t_s)
        if self._cpp_model is not None and get_cpp_backend() is not None:
            res = self._cpp_model.evaluate_tuple(t)
            rot = np.asarray(res[7], dtype=np.float64).reshape(3, 3)
            return DeckState3D(
                time_s=t,
                pos_enu_m=tuple(res[0]),
                vel_enu_m_s=tuple(res[1]),
                accel_enu_m_s2=tuple(res[2]),
                quat_wxyz=tuple(res[3]),
                omega_world_rad_s=tuple(res[4]),
                alpha_world_rad_s2=tuple(res[5]),
                normal_enu=tuple(res[6]),
                rot_wb=rot,
                roll_rad=float(res[8]),
                pitch_rad=float(res[9]),
                yaw_rad=float(res[10]),
                heave_m=float(res[11]),
                tilt_deg=float(res[12]),
            )

        if not self.cfg.enabled:
            return DeckState3D(
                time_s=t,
                pos_enu_m=(
                    self.cfg.anchor_xy_m[0],
                    self.cfg.anchor_xy_m[1],
                    self.cfg.deck_mean_z_m,
                ),
                vel_enu_m_s=(0.0, 0.0, 0.0),
                accel_enu_m_s2=(0.0, 0.0, 0.0),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_world_rad_s=(0.0, 0.0, 0.0),
                alpha_world_rad_s2=(0.0, 0.0, 0.0),
                normal_enu=(0.0, 0.0, 1.0),
                rot_wb=np.eye(3, dtype=np.float64),
                roll_rad=0.0,
                pitch_rad=0.0,
                yaw_rad=0.0,
                heave_m=0.0,
                tilt_deg=0.0,
            )

        sx = sx_d = sx_dd = 0.0
        sy = sy_d = sy_dd = 0.0
        sz = sz_d = sz_dd = 0.0
        phi = phi_d = phi_dd = 0.0
        th = th_d = th_dd = 0.0
        psi = psi_d = psi_dd = 0.0

        for i in range(len(self._act_omega)):
            w = self._act_omega[i]
            w2 = self._act_omega2[i]
            wt = w * t
            c_wt, s_wt = cos(wt), sin(wt)

            vx_c = self._ac_surge[i] * c_wt - self._as_surge[i] * s_wt
            vx_s = self._as_surge[i] * c_wt + self._ac_surge[i] * s_wt
            sx += vx_c
            sx_d -= w * vx_s
            sx_dd -= w2 * vx_c

            vy_c = self._ac_sway[i] * c_wt - self._as_sway[i] * s_wt
            vy_s = self._as_sway[i] * c_wt + self._ac_sway[i] * s_wt
            sy += vy_c
            sy_d -= w * vy_s
            sy_dd -= w2 * vy_c

            vz_c = self._ac_heave[i] * c_wt - self._as_heave[i] * s_wt
            vz_s = self._as_heave[i] * c_wt + self._ac_heave[i] * s_wt
            sz += vz_c
            sz_d -= w * vz_s
            sz_dd -= w2 * vz_c

            vr_c = self._ac_roll[i] * c_wt - self._as_roll[i] * s_wt
            vr_s = self._as_roll[i] * c_wt + self._ac_roll[i] * s_wt
            phi += vr_c
            phi_d -= w * vr_s
            phi_dd -= w2 * vr_c

            vp_c = self._ac_pitch[i] * c_wt - self._as_pitch[i] * s_wt
            vp_s = self._as_pitch[i] * c_wt + self._ac_pitch[i] * s_wt
            th += vp_c
            th_d -= w * vp_s
            th_dd -= w2 * vp_c

            vw_c = self._ac_yaw[i] * c_wt - self._as_yaw[i] * s_wt
            vw_s = self._as_yaw[i] * c_wt + self._ac_yaw[i] * s_wt
            psi += vw_c
            psi_d -= w * vw_s
            psi_dd -= w2 * vw_c

        yaw_tot = radians(self.cfg.barge_heading_deg) + psi
        cy, syaw = cos(yaw_tot), sin(yaw_tot)
        cp, sp = cos(th), sin(th)
        cr, sr = cos(phi), sin(phi)

        if self.cfg.use_dynamic_yaw:
            cyaw_d = -syaw * psi_d
            syaw_d = cy * psi_d
            cyaw_dd = -cy * (psi_d * psi_d) - syaw * psi_dd
            syaw_dd = -syaw * (psi_d * psi_d) + cy * psi_dd
            ex = self.cfg.anchor_xy_m[0] + cy * sx - syaw * sy
            ey = self.cfg.anchor_xy_m[1] + syaw * sx + cy * sy
            vx = (cyaw_d * sx + cy * sx_d) - (syaw_d * sy + syaw * sy_d)
            vy = (syaw_d * sx + syaw * sx_d) + (cyaw_d * sy + cy * sy_d)
            ax = (cyaw_dd * sx + 2.0 * cyaw_d * sx_d + cy * sx_dd) - (
                syaw_dd * sy + 2.0 * syaw_d * sy_d + syaw * sy_dd
            )
            ay = (syaw_dd * sx + 2.0 * syaw_d * sx_d + syaw * sx_dd) + (
                cyaw_dd * sy + 2.0 * cyaw_d * sy_d + cy * sy_dd
            )
        else:
            cb, sb = self._cos_barge, self._sin_barge
            ex = self.cfg.anchor_xy_m[0] + cb * sx - sb * sy
            ey = self.cfg.anchor_xy_m[1] + sb * sx + cb * sy
            vx = cb * sx_d - sb * sy_d
            vy = sb * sx_d + cb * sy_d
            ax = cb * sx_dd - sb * sy_dd
            ay = sb * sx_dd + cb * sy_dd
        ez = (self.cfg.deck_mean_z_m - self.cfg.freeboard_z_m) + sz
        vz = sz_d
        az = sz_dd

        if self._dp_amp_x > 0.0:
            anx = self._dp_w_x * t + self._dp_ph_x
            any_ = self._dp_w_y * t + self._dp_ph_y
            cx_dp, sx_dp = cos(anx), sin(anx)
            cy_dp, sy_dp = cos(any_), sin(any_)
            ex += self._dp_amp_x * cx_dp
            vx -= self._dp_amp_x * self._dp_w_x * sx_dp
            ax -= self._dp_amp_x * self._dp_w_x * self._dp_w_x * cx_dp
            ey += self._dp_amp_y * cy_dp
            vy -= self._dp_amp_y * self._dp_w_y * sy_dp
            ay -= self._dp_amp_y * self._dp_w_y * self._dp_w_y * cy_dp

        rot_wb = np.array(
            [
                [cy * cp, cy * sp * sr - syaw * cr, cy * sp * cr + syaw * sr],
                [syaw * cp, syaw * sp * sr + cy * cr, syaw * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float64,
        )

        cy2, sy2 = cos(0.5 * yaw_tot), sin(0.5 * yaw_tot)
        cp2, sp2 = cos(0.5 * th), sin(0.5 * th)
        cr2, sr2 = cos(0.5 * phi), sin(0.5 * phi)
        q = normalize_quat_wxyz(
            (
                cr2 * cp2 * cy2 + sr2 * sp2 * sy2,
                sr2 * cp2 * cy2 - cr2 * sp2 * sy2,
                cr2 * sp2 * cy2 + sr2 * cp2 * sy2,
                cr2 * cp2 * sy2 - sr2 * sp2 * cy2,
            ),
            canonical=True,
        )

        om_w = (
            -syaw * th_d + (cy * cp) * phi_d,
            cy * th_d + (syaw * cp) * phi_d,
            psi_d - sp * phi_d,
        )
        al_w = (
            -cy * psi_d * th_d
            - syaw * th_dd
            + (-syaw * psi_d * cp - cy * sp * th_d) * phi_d
            + (cy * cp) * phi_dd,
            -syaw * psi_d * th_d
            + cy * th_dd
            + (cy * psi_d * cp - syaw * sp * th_d) * phi_d
            + (syaw * cp) * phi_dd,
            psi_dd - cp * th_d * phi_d - sp * phi_dd,
        )
        n_enu = (float(rot_wb[0, 2]), float(rot_wb[1, 2]), float(rot_wb[2, 2]))
        if self.cfg.freeboard_z_m != 0.0:
            z_fb = self.cfg.freeboard_z_m
            rfx, rfy, rfz = z_fb * n_enu[0], z_fb * n_enu[1], z_fb * n_enu[2]
            ox, oy, oz = om_w
            alx, aly, alz = al_w
            vfx = oy * rfz - oz * rfy
            vfy = oz * rfx - ox * rfz
            vfz = ox * rfy - oy * rfx
            afx = (aly * rfz - alz * rfy) + (oy * vfz - oz * vfy)
            afy = (alz * rfx - alx * rfz) + (oz * vfx - ox * vfz)
            afz = (alx * rfy - aly * rfx) + (ox * vfy - oy * vfx)
            ex += rfx
            ey += rfy
            ez += rfz
            vx += vfx
            vy += vfy
            vz += vfz
            ax += afx
            ay += afy
            az += afz
        tilt_deg = degrees(acos(max(-1.0, min(1.0, n_enu[2]))))

        return DeckState3D(
            time_s=t,
            pos_enu_m=(ex, ey, ez),
            vel_enu_m_s=(vx, vy, vz),
            accel_enu_m_s2=(ax, ay, az),
            quat_wxyz=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
            omega_world_rad_s=om_w,
            alpha_world_rad_s2=al_w,
            normal_enu=n_enu,
            rot_wb=rot_wb,
            roll_rad=phi,
            pitch_rad=th,
            yaw_rad=psi,
            heave_m=sz,
            tilt_deg=tilt_deg,
        )


@dataclass(frozen=True, slots=True)
class DeckDatalinkPacket3D:
    """Strictly causal delayed, noisy, dropout-corrupted RF barge telemetry packet."""

    valid: bool = False
    time_s: float = 0.0
    pos_enu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    omega_world_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)


class AsdsDatalink3D:
    """Bit-exact SplitMix64 RF datalink simulator mirroring `AsdsDatalinkCpp`."""

    def __init__(
        self,
        *,
        seed: int = 0,
        delay_steps: int = 3,
        pos_noise_m: float = 0.02,
        vel_noise_m_s: float = 0.015,
        att_noise_deg: float = 0.05,
        omega_noise_deg_s: float = 0.05,
        dropout_prob: float = 0.02,
    ) -> None:
        self.delay_steps = max(0, min(int(delay_steps), 15))
        self.pos_noise_m = max(0.0, float(pos_noise_m))
        self.vel_noise_m_s = max(0.0, float(vel_noise_m_s))
        self.att_noise_deg = max(0.0, float(att_noise_deg))
        self.omega_noise_deg_s = max(0.0, float(omega_noise_deg_s))
        self.dropout_prob = max(0.0, min(1.0, float(dropout_prob)))
        self._rng_state = (int(seed) & _MASK64) ^ 0xA5D5DA7A117C0001
        self._buf: deque[DeckDatalinkPacket3D] = deque(maxlen=self.delay_steps + 1)

    def _next_pair(self) -> tuple[float, float]:
        self._rng_state, u1 = _splitmix64_step(self._rng_state)
        if u1 < 1e-15:
            u1 = 1e-15
        self._rng_state, u2 = _splitmix64_step(self._rng_state)
        r = sqrt(-2.0 * log(u1))
        th = 2.0 * pi * u2
        return r * cos(th), r * sin(th)

    def sample(self, deck: DeckState3D) -> DeckDatalinkPacket3D:
        """Emit one delayed, noisy, dropout-corrupted RF barge telemetry packet."""
        n0, n1 = self._next_pair()
        n2, n3 = self._next_pair()
        n4, n5 = self._next_pair()
        n6, n7 = self._next_pair()
        n8, n9 = self._next_pair()
        n10, n11 = self._next_pair()

        pos_n = (
            deck.pos_enu_m[0] + n0 * self.pos_noise_m,
            deck.pos_enu_m[1] + n1 * self.pos_noise_m,
            deck.pos_enu_m[2] + n2 * self.pos_noise_m,
        )
        vel_n = (
            deck.vel_enu_m_s[0] + n3 * self.vel_noise_m_s,
            deck.vel_enu_m_s[1] + n4 * self.vel_noise_m_s,
            deck.vel_enu_m_s[2] + n5 * self.vel_noise_m_s,
        )
        sig_att = radians(self.att_noise_deg)
        if sig_att > 0.0:
            dth = np.array([n6 * sig_att, n7 * sig_att, n8 * sig_att], dtype=np.float64)
            q_arr = normalize_quat_wxyz(
                quat_multiply_wxyz(
                    deck.quat_wxyz, axis_angle_to_quat_wxyz(dth, float(np.linalg.norm(dth)))
                ),
                canonical=True,
            )
            q_n = (float(q_arr[0]), float(q_arr[1]), float(q_arr[2]), float(q_arr[3]))
        else:
            q_n = deck.quat_wxyz
        sig_om = radians(self.omega_noise_deg_s)
        om_n = (
            deck.omega_world_rad_s[0] + n9 * sig_om,
            deck.omega_world_rad_s[1] + n10 * sig_om,
            deck.omega_world_rad_s[2] + n11 * sig_om,
        )

        pkt = DeckDatalinkPacket3D(
            valid=True,
            time_s=deck.time_s,
            pos_enu_m=pos_n,
            vel_enu_m_s=vel_n,
            quat_wxyz=q_n,
            omega_world_rad_s=om_n,
        )
        self._buf.append(pkt)
        delayed = self._buf[0]

        self._rng_state, u_drop = _splitmix64_step(self._rng_state)
        if self.dropout_prob > 0.0 and u_drop < self.dropout_prob:
            return DeckDatalinkPacket3D(valid=False)
        return delayed
