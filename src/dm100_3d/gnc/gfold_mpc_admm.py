"""Pure-Python IEEE-754 float64 mirror of `GfoldMpcAdmmCpp` (B13 + L9.1).

5 Hz First-Order Hold (FOH) ADMM GFOLD Convex MPC with:
  - Fixed N = 12 intervals (M = 13 control/state nodes), FOH continuous thrust interpolation
  - Explicit thrust slew regularization `w_du * ||u_{k+1} - u_k||^2`
  - 2-pass sequential mass linearization warm-started from previous trajectory
  - Exponentially decaying 3D aero drag + terminal ground-effect cushion feedforward
  - Exact closed-form 3D spherical-cap (thrust shell + tilt cone) & glide-slope cone projections
  - Pre-factorized 13x13 Cholesky + exact 2x2 Schur complement vertical terminal equality
  - 5-probe moving ASDS deck wave-phase synchronization
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, cos, degrees, exp, hypot, isfinite, radians, sin, sqrt, tan
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from dm100_3d.config import G0


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(x: float) -> float:
    u = _clamp(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True, slots=True)
class GfoldAdmmConfig:
    replan_period_s: float = 0.20
    lead_time_s: float = 0.02
    max_tilt_deg: float = 11.5
    final_tilt_deg: float = 1.5
    vertical_align_alt_m: float = 50.0
    glide_slope_max_deg: float = 65.0
    pad_margin_m: float = 2.0
    rho_u: float = 1.8
    w_du: float = 0.08
    w_lat_u: float = 0.22
    w_z_quad: float = 0.03
    w_fuel_lin: float = 0.35
    w_term_p_xy: float = 1_600.0
    w_term_v_xy: float = 900.0
    horiz_aero_decay_gain: float = 0.35
    admm_iters_pass0: int = 55
    admm_iters_pass1: int = 30
    moving_deck_enabled: bool = False
    max_fallback_hold_s: float = 1.50
    use_v82_mode: bool = False


@dataclass(frozen=True, slots=True)
class GfoldAdmmSolution:
    feasible: bool
    is_foh: bool
    lossless_ok: bool
    status: str
    iterations: int
    solve_ms: float
    plan_start_s: float
    flight_time_s: float
    dt_s: float
    k_vert: int
    lossless_ratio_0: float
    times_s: tuple[float, ...]
    pos_enu_m: tuple[tuple[float, float, float], ...]
    vel_enu_m_s: tuple[tuple[float, float, float], ...]
    accel_enu_m_s2: tuple[tuple[float, float, float], ...]  # N+1 FOH nodes
    mass_kg: tuple[float, ...]
    fuel_burned_kg: float
    converged: bool = False


class OnlineGfoldMpcAdmm3D:
    """Bit-accurate Python mirror of `dm100::gnc::GfoldMpcAdmmCpp` (FOH ADMM GFOLD MPC)."""

    K_N = 12
    K_M = 13

    def __init__(self, config: GfoldAdmmConfig | None = None) -> None:
        self.cfg = config or GfoldAdmmConfig()
        self.last_valid_solution: GfoldAdmmSolution | None = None
        self.prev_valid_solution: GfoldAdmmSolution | None = None
        self.last_lam_u: NDArray[np.float64] | None = None
        self.last_rho_u: float = 22.0
        self.blend_start_time_s: float = -1e9
        self.last_solve_time_s: float = -1e9
        self.last_valid_solve_time_s: float = -1e9
        self.total_solves: int = 0
        self.total_valid_solves: int = 0
        self.total_converged_solves: int = 0
        self.max_solve_ms: float = 0.0
        self.max_iterations: int = 0

    @staticmethod
    def _cholesky_factor(a_mat: NDArray[np.float64]) -> NDArray[np.float64] | None:
        m = a_mat.shape[0]
        l_mat = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i + 1):
                s = float(a_mat[i, j])
                for k in range(j):
                    s -= float(l_mat[i, k] * l_mat[j, k])
                if i == j:
                    if s <= 1e-15 or not isfinite(s):
                        return None
                    l_mat[i, j] = sqrt(s)
                else:
                    l_mat[i, j] = s / float(l_mat[j, j])
        return l_mat

    @staticmethod
    def _cholesky_solve(
        l_mat: NDArray[np.float64], rhs: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        m = l_mat.shape[0]
        y = np.zeros(m, dtype=np.float64)
        for i in range(m):
            s = float(rhs[i])
            for k in range(i):
                s -= float(l_mat[i, k] * y[k])
            y[i] = s / float(l_mat[i, i])
        x = np.zeros(m, dtype=np.float64)
        for i in range(m - 1, -1, -1):
            s = float(y[i])
            for k in range(i + 1, m):
                s -= float(l_mat[k, i] * x[k])
            x[i] = s / float(l_mat[i, i])
        return x

    @staticmethod
    def _project_thrust_cone(
        vx: float,
        vy: float,
        vz: float,
        a_min: float,
        a_max: float,
        theta_max: float,
        nx: float,
        ny: float,
        nz: float,
    ) -> tuple[float, float, float]:
        v_par = vx * nx + vy * ny + vz * nz
        px = vx - v_par * nx
        py = vy - v_par * ny
        pz = vz - v_par * nz
        v_perp = sqrt(px * px + py * py + pz * pz)
        phi = _clamp(atan2(v_perp, v_par), 0.0, theta_max)
        c_phi = cos(phi)
        s_phi = sin(phi)
        r_opt = _clamp(v_par * c_phi + v_perp * s_phi, a_min, a_max)
        if v_perp > 1e-12:
            inv_vp = 1.0 / v_perp
            return (
                r_opt * (c_phi * nx + s_phi * px * inv_vp),
                r_opt * (c_phi * ny + s_phi * py * inv_vp),
                r_opt * (c_phi * nz + s_phi * pz * inv_vp),
            )
        return (r_opt * nx, r_opt * ny, r_opt * nz)

    @staticmethod
    def _project_glideslope_cone(
        px: float, py: float, pz: float, z_targ: float, tan_gs: float, r_pad: float
    ) -> tuple[float, float, float]:
        r = hypot(px, py)
        dz = pz - z_targ
        if dz >= 0.0 and r <= tan_gs * dz + r_pad:
            return (px, py, pz)
        if r <= r_pad:
            return (px, py, z_targ)
        dr = r - r_pad
        alpha = (tan_gs * dr + dz) / (1.0 + tan_gs * tan_gs)
        if alpha <= 0.0:
            sc = r_pad / max(r, 1e-12)
            return (px * sc, py * sc, z_targ)
        r_new = r_pad + tan_gs * alpha
        sc = r_new / max(r, 1e-12)
        return (px * sc, py * sc, z_targ + alpha)

    def _compute_k_vert(self, h0_m: float, z_target_m: float, z_deck_ref_m: float) -> int:
        n = self.K_N
        align_base = 34.0 if self.cfg.use_v82_mode else self.cfg.vertical_align_alt_m
        align_h = max(align_base, z_target_m + (14.0 if self.cfg.use_v82_mode else 12.0))
        if h0_m <= align_h:
            return 0 if z_target_m <= 1.0 else max(1, n - 2)
        sol = self.last_valid_solution
        if sol is not None and len(sol.pos_enu_m) == n + 1:
            for k in range(1, n):
                if (sol.pos_enu_m[k][2] - z_deck_ref_m) <= align_h:
                    return max(1, min(n - 2, k))
        return max(1, min(n - 2, int(round(0.75 * n))))

    def _solve_fixed_tf(
        self,
        tf: float,
        time_s: float,
        pos0: tuple[float, float, float],
        vel0: tuple[float, float, float],
        mass0_kg: float,
        dry_mass_kg: float,
        t_min_n: float,
        t_max_n: float,
        isp_eff_s: float,
        gravity_m_s2: float,
        v_touchdown_m_s: float,
        z_target_m: float,
        moving_deck: bool,
        k_vert: int,
        a_ext: NDArray[np.float64],
        p_targ: tuple[float, float, float],
        v_targ: tuple[float, float, float],
        n_targ: tuple[float, float, float],
        a_aero_now_enu_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0),
        relaxed: bool = False,
    ) -> tuple[GfoldAdmmSolution | None, int, float, NDArray[np.float64] | None, float]:
        if tf <= 0.4 or not isfinite(tf):
            return None, 0, 1e9, None, 22.0
        n = self.K_N
        m = self.K_M
        dt = tf / n
        dt2 = dt * dt
        ox, oy, oz_d = float(p_targ[0]), float(p_targ[1]), float(p_targ[2])
        z_targ_abs = oz_d + z_target_m
        vz_targ_raw = float(v_targ[2]) - abs(v_touchdown_m_s)
        vz_targ_abs = min(vz_targ_raw, -0.35) if self.cfg.use_v82_mode else vz_targ_raw
        p0_rel = (float(pos0[0]) - ox, float(pos0[1]) - oy, float(pos0[2]))
        v0 = (float(vel0[0]), float(vel0[1]), float(vel0[2]))

        n_nrm = sqrt(n_targ[0] ** 2 + n_targ[1] ** 2 + n_targ[2] ** 2)
        if n_nrm > 1e-6:
            nx_h, ny_h, nz_h = n_targ[0] / n_nrm, n_targ[1] / n_nrm, n_targ[2] / n_nrm
        else:
            nx_h, ny_h, nz_h = 0.0, 0.0, 1.0

        mv = np.zeros((m, m), dtype=np.float64)
        mp = np.zeros((m, m), dtype=np.float64)
        v_free = np.zeros((3, m), dtype=np.float64)
        p_free = np.zeros((3, m), dtype=np.float64)
        for ax in range(3):
            v_free[ax, 0] = v0[ax]
            p_free[ax, 0] = p0_rel[ax]
        for k in range(n):
            dk = (float(a_ext[k, 0]), float(a_ext[k, 1]), float(a_ext[k, 2]) - gravity_m_s2)
            for ax in range(3):
                v_free[ax, k + 1] = v_free[ax, k] + dt * dk[ax]
                p_free[ax, k + 1] = p_free[ax, k] + dt * v_free[ax, k] + 0.5 * dt2 * dk[ax]
            for j in range(k + 2):
                mv_val = float(mv[k, j])
                if j == k:
                    mv_val += 0.5 * dt
                if j == k + 1:
                    mv_val += 0.5 * dt
                mv[k + 1, j] = mv_val
                mp_val = float(mp[k, j]) + dt * float(mv[k, j])
                if j == k:
                    mp_val += dt2 / 3.0
                if j == k + 1:
                    mp_val += dt2 / 6.0
                mp[k + 1, j] = mp_val

        r_xy_0 = hypot(p0_rel[0], p0_rel[1])
        v_xy_0 = hypot(v0[0] - v_targ[0], v0[1] - v_targ[1])
        r_stop_0 = hypot(
            p0_rel[0] + 2.0 * (v0[0] - v_targ[0]), p0_rel[1] + 2.0 * (v0[1] - v_targ[1])
        )
        alt_rel = float(pos0[2]) - oz_d
        base_max_tilt_deg = 12.0 if self.cfg.use_v82_mode else self.cfg.max_tilt_deg
        eff_max_tilt_deg = base_max_tilt_deg + (
            (
                (
                    3.2
                    + 7.5
                    * _smoothstep((r_xy_0 - 105.0) / 35.0)
                    * _smoothstep((alt_rel - 80.0) / 60.0)
                    + 8.4
                    * _smoothstep((r_xy_0 - 135.0) / 30.0)
                    * _smoothstep((alt_rel - 110.0) / 70.0)
                )
                if moving_deck
                else (
                    2.5
                    + 5.0
                    * _smoothstep((r_xy_0 - 45.0) / 35.0)
                    * _smoothstep((alt_rel - 45.0) / 45.0)
                )
            )
            * _smoothstep((max(r_xy_0, r_stop_0) - 55.0) / 65.0)
            if self.cfg.use_v82_mode
            else 2.5 * _smoothstep((max(r_xy_0, r_stop_0) - 60.0) / 65.0)
        )
        u_emg = _clamp((max(r_stop_0, 2.2 * v_xy_0) - 3.5) / 6.0, 0.0, 1.0)
        emg_s = u_emg * u_emg * (3.0 - 2.0 * u_emg)
        emg_floor = (
            2.5 + 5.5 * emg_s * _clamp((alt_rel - 18.0) / 22.0, 0.0, 1.0)
            if self.cfg.use_v82_mode
            else 3.0 + 7.0 * emg_s * _clamp((alt_rel - 14.0) / 18.0, 0.0, 1.0)
        )
        alt_frac = (
            _clamp((alt_rel - 30.0) / 56.0, 0.0, 1.0)
            if self.cfg.use_v82_mode
            else (
                _clamp((alt_rel - 34.0) / 52.0, 0.0, 1.0)
                if moving_deck
                else _clamp((alt_rel - 48.0) / 70.0, 0.0, 1.0)
            )
        )
        final_tilt_eff = 1.8 if self.cfg.use_v82_mode else self.cfg.final_tilt_deg
        top_base_deg = 2.5 if self.cfg.use_v82_mode else 3.0
        top_tilt_deg = max(top_base_deg + (eff_max_tilt_deg - top_base_deg) * alt_frac, emg_floor)
        mid_tilt_deg = min(
            max(
                (4.2 if moving_deck else 3.2)
                if self.cfg.use_v82_mode
                else (4.8 if moving_deck else 3.5),
                (0.80 if self.cfg.use_v82_mode else 0.85) * emg_floor,
            ),
            top_tilt_deg,
        )
        emg_kv_deg = (
            final_tilt_eff
            if self.cfg.use_v82_mode
            else (
                max(final_tilt_eff, 0.55 * emg_floor)
                if (emg_floor > 3.5 and alt_rel > 20.0)
                else final_tilt_eff
            )
        )
        r_trk_asds = max(
            hypot(
                float(p0_rel[0]) + 1.75 * (float(v0[0]) - float(v_targ[0])),
                float(p0_rel[1]) + 1.75 * (float(v0[1]) - float(v_targ[1])),
            ),
            1.75 * v_xy_0,
        )
        w_lo_v82 = 1.0 - _smoothstep((alt_rel - 24.0) / 14.0)
        u_asds_trk = (
            _smoothstep((r_trk_asds - 0.85) / 2.40)
            * _smoothstep((alt_rel - 14.0) / 14.0)
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        u_asds_trk_hi = (
            _smoothstep((r_trk_asds - 4.00) / 2.50)
            * _smoothstep((alt_rel - 10.0) / 10.0)
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        u_v_emg_asds = (
            _smoothstep((v_xy_0 - 1.8) / 1.4) * _smoothstep((alt_rel - 8.0) / 6.0) * w_lo_v82
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        r_trk_rtls = max(
            hypot(
                float(p0_rel[0]) + 1.75 * float(v0[0]),
                float(p0_rel[1]) + 1.75 * float(v0[1]),
            ),
            1.75 * v_xy_0,
        )
        u_rtls_trk = (
            _smoothstep((r_trk_rtls - 2.60) / 1.80) * _smoothstep((alt_rel - 9.5) / 10.0)
            if (self.cfg.use_v82_mode and (not moving_deck))
            else 0.0
        )
        w_lo_rtls_v82 = 1.0 - _smoothstep((alt_rel - 34.0) / 16.0)
        u_v_emg_rtls = (
            _smoothstep((v_xy_0 - 2.2) / 1.5) * _smoothstep((alt_rel - 9.5) / 10.0) * w_lo_rtls_v82
            if (self.cfg.use_v82_mode and (not moving_deck))
            else 0.0
        )
        u_v_fast_asds = (
            _smoothstep((v_xy_0 - 3.5) / 2.0) * _smoothstep((alt_rel - 8.0) / 5.0)
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        u_v_fast_rtls = (
            _smoothstep((v_xy_0 - 3.0) / 1.8) * _smoothstep((alt_rel - 8.0) / 5.0)
            if (self.cfg.use_v82_mode and (not moving_deck))
            else 0.0
        )
        a_wind_cone = hypot(float(a_aero_now_enu_m_s2[0]), float(a_aero_now_enu_m_s2[1]))
        w_need_wind_pad = (
            _smoothstep((v_xy_0 - 1.4) / 1.4)
            if moving_deck
            else max(_smoothstep((v_xy_0 - 2.0) / 1.5), _smoothstep((r_xy_0 - 3.0) / 2.5))
        )
        wind_cone_cap_deg = 6.5 if moving_deck else 5.0
        wind_cone_pad_deg = (
            _clamp(degrees(atan2(a_wind_cone, max(gravity_m_s2, 1.0))), 0.0, wind_cone_cap_deg)
            * _smoothstep((alt_rel - 9.0) / 10.0)
            * w_need_wind_pad
            if self.cfg.use_v82_mode
            else 0.0
        )
        ux_to_pad = -float(p0_rel[0]) / max(r_xy_0, 1.0)
        uy_to_pad = -float(p0_rel[1]) / max(r_xy_0, 1.0)
        v_app_0 = max(
            0.0,
            ux_to_pad * (float(v0[0]) - float(v_targ[0]))
            + uy_to_pad * (float(v0[1]) - float(v_targ[1])),
        )
        a_tail_0 = ux_to_pad * float(a_aero_now_enu_m_s2[0]) + uy_to_pad * float(
            a_aero_now_enu_m_s2[1]
        )
        a_brk_eff = _clamp(1.68 - 1.35 * a_tail_0, 0.68, 2.35)
        v_brk_0 = max(v_app_0, v_xy_0 * (1.0 - _smoothstep((r_xy_0 - 10.0) / 10.0)))
        brk_ratio_0 = (v_brk_0 * v_brk_0) / (2.0 * a_brk_eff * max(r_xy_0, 5.0))
        w_v_early = (
            _smoothstep((brk_ratio_0 - 0.54) / 0.24)
            * _smoothstep((v_brk_0 - 3.6) / 2.2)
            * _smoothstep((alt_rel - 14.0) / 14.0)
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        th_kv_v82 = (
            (
                (
                    final_tilt_eff
                    + 3.4 * u_asds_trk
                    + 3.6 * u_asds_trk_hi
                    + 4.5 * u_v_emg_asds
                    + 2.8 * u_v_fast_asds
                    + wind_cone_pad_deg
                )
                if moving_deck
                else (
                    final_tilt_eff
                    + 6.8 * u_rtls_trk
                    + 4.5 * u_v_emg_rtls
                    + 3.5 * u_v_fast_rtls
                    + wind_cone_pad_deg
                )
            )
            if self.cfg.use_v82_mode
            else final_tilt_eff
        )
        w_early_cone = w_v_early * _smoothstep((alt_rel - 18.0) / 18.0)
        wind_early_pad = (wind_cone_pad_deg * w_early_cone) if moving_deck else 0.0
        top_tilt_eff = max(top_tilt_deg + 4.5 * w_early_cone + wind_early_pad, th_kv_v82)
        mid_tilt_eff = min(
            max(mid_tilt_deg + 4.2 * w_early_cone + wind_early_pad, th_kv_v82), top_tilt_eff
        )
        theta_lim = np.zeros(m, dtype=np.float64)
        for k in range(m):
            if k >= k_vert:
                if self.cfg.use_v82_mode and th_kv_v82 > final_tilt_eff + 1e-6:
                    if k < n - 2:
                        th_deg = th_kv_v82
                    elif k == n - 2:
                        th_deg = 0.5 * (th_kv_v82 + final_tilt_eff)
                    else:
                        th_deg = final_tilt_eff
                else:
                    th_deg = emg_kv_deg if k < n else final_tilt_eff
            else:
                frac_rem = (k_vert - k) / max(k_vert, 1)
                th_deg = mid_tilt_eff + (top_tilt_eff - mid_tilt_eff) * (frac_rem**0.75)
            theta_lim[k] = radians(th_deg)

        rho_u = _clamp(22.0 + 1.4 * tf, 22.0, 52.0) if self.cfg.use_v82_mode else self.cfg.rho_u
        w_du_eff = 0.50 if self.cfg.use_v82_mode else self.cfg.w_du
        w_fast_asds = (
            _smoothstep((v_xy_0 - 4.0) / 2.5) * (1.0 - _smoothstep((alt_rel - 85.0) / 25.0))
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        w_big_slew = (
            _smoothstep((r_xy_0 - 32.0) / 32.0)
            * _smoothstep((alt_rel - 30.0) / 35.0)
            * (1.0 - 0.70 * w_fast_asds)
            * (1.0 - 0.95 * w_v_early)
            * (
                1.0
                - 0.55 * _smoothstep((v_xy_0 - 7.5) / 2.5) * _smoothstep((48.0 - alt_rel) / 16.0)
            )
            * (
                1.0
                - 0.65 * _smoothstep((v_xy_0 - 9.5) / 2.5) * _smoothstep((95.0 - alt_rel) / 25.0)
            )
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        w_mid_slew = (
            _smoothstep((alt_rel - 25.0) / 18.0)
            * (1.0 - _smoothstep((alt_rel - 70.0) / 30.0))
            * (1.0 - 0.55 * w_fast_asds)
            * (1.0 - 0.80 * w_v_early)
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        w_du_xy = w_du_eff + 1.1 * w_mid_slew + 4.5 * w_big_slew
        w_lat_eff = 0.30 if self.cfg.use_v82_mode else self.cfg.w_lat_u
        w_z_eff = 0.14 if self.cfg.use_v82_mode else self.cfg.w_z_quad
        w_fuel_eff = 0.02 if self.cfg.use_v82_mode else self.cfg.w_fuel_lin
        tf2 = max(tf * tf, 1.0)
        rho_p = 4.0 / (tf2 * tf2)
        wp_xy = self.cfg.w_term_p_xy / tf2
        wv_xy = self.cfg.w_term_v_xy

        w_corr_env = (
            _smoothstep(
                (alt_rel - (12.0 if moving_deck else 28.0)) / (22.0 if moving_deck else 26.0)
            )
            if self.cfg.use_v82_mode
            else 0.0
        )
        w_fast_rtls = (
            _smoothstep((v_xy_0 - 4.2) / 2.8) * (1.0 - _smoothstep((alt_rel - 95.0) / 30.0))
            if (not moving_deck)
            else 0.0
        )
        w_drift_asds = (
            _smoothstep((r_xy_0 - 1.8) / 1.8)
            * (1.0 - _smoothstep((alt_rel - 55.0) / 20.0))
            * (1.0 - w_fast_asds)
            if (self.cfg.use_v82_mode and moving_deck)
            else 0.0
        )
        cp_corr_gain = (
            ((6_000.0 + 6_500.0 * w_drift_asds) * (1.0 - 0.35 * w_big_slew))
            if moving_deck
            else (
                10_000.0 * (1.0 - 0.55 * w_fast_rtls * (1.0 - _smoothstep((r_xy_0 - 24.0) / 16.0)))
            )
        )
        cv_corr_gain = (
            (180.0 + 360.0 * w_fast_asds + 560.0 * w_v_early)
            if moving_deck
            else (150.0 + 420.0 * w_fast_rtls)
        )
        w_cp_base = (w_corr_env * cp_corr_gain / (tf2 * tf2)) if w_corr_env > 1e-6 else 0.0
        w_cv_base = (w_corr_env * cv_corr_gain / tf2) if w_corr_env > 1e-6 else 0.0

        h_xy = np.zeros((m, m), dtype=np.float64)
        h_z = np.zeros((m, m), dtype=np.float64)
        mp_sub = mp[1:n, :]
        gs_mat = rho_p * (mp_sub.T @ mp_sub)
        if w_cp_base > 0.0 or w_cv_base > 0.0:
            fk_arr = np.arange(1, n, dtype=np.float64) / float(n)
            wp_vec = w_cp_base * (fk_arr * fk_arr * fk_arr)
            wv_vec = w_cv_base * (0.44 * w_v_early + (1.0 - 0.44 * w_v_early) * (fk_arr * fk_arr))
            mv_sub = mv[1:n, :]
            corr_mat = (mp_sub.T * wp_vec) @ mp_sub + (mv_sub.T * wv_vec) @ mv_sub
        else:
            corr_mat = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(m):
                gs_term = float(gs_mat[i, j])
                corr_term = float(corr_mat[i, j])
                slew_term_z = 0.0
                slew_term_xy = 0.0
                if i == j:
                    diag_d = 1.0 if (i == 0 or i == m - 1) else 2.0
                    slew_term_z = diag_d * w_du_eff
                    slew_term_xy = diag_d * w_du_xy
                elif i + 1 == j or j + 1 == i:
                    slew_term_z = -w_du_eff
                    slew_term_xy = -w_du_xy
                diag_xy = (w_lat_eff + rho_u) if i == j else 0.0
                fl_w = (
                    0.70 * ((i - k_vert + 1) / max(n - k_vert + 1, 1))
                    if (self.cfg.use_v82_mode and i == j and i >= k_vert)
                    else 0.0
                )
                diag_z = (w_z_eff + rho_u + fl_w) if i == j else 0.0
                term_xy = (
                    0.0
                    if self.cfg.use_v82_mode
                    else (wp_xy * float(mp[n, i] * mp[n, j]) + wv_xy * float(mv[n, i] * mv[n, j]))
                )
                h_xy[i, j] = diag_xy + slew_term_xy + gs_term + term_xy + corr_term
                h_z[i, j] = diag_z + slew_term_z + gs_term

        l_xy = self._cholesky_factor(h_xy)
        l_z = self._cholesky_factor(h_z)
        if l_xy is None or l_z is None:
            return None, 0, 1e9, None, rho_u

        az0 = mp[n, :].copy()
        az1 = mv[n, :].copy()
        yz0 = self._cholesky_solve(l_z, az0)
        yz1 = self._cholesky_solve(l_z, az1)
        s00 = float(np.dot(az0, yz0)) + (
            (2e-2 if relaxed else 2e-4) if self.cfg.use_v82_mode else 0.0
        )
        s01 = float(np.dot(az0, yz1))
        s11 = float(np.dot(az1, yz1)) + (
            (2e-2 if relaxed else 4e-4) if self.cfg.use_v82_mode else 0.0
        )
        det_s = s00 * s11 - s01 * s01
        if abs(det_s) < 1e-18 or not isfinite(det_s):
            return None, 0, 1e9, None, rho_u
        inv_det = 1.0 / det_s
        si00 = s11 * inv_det
        si01 = -s01 * inv_det
        si11 = s00 * inv_det
        bz0 = z_targ_abs - float(p_free[2, n])
        bz1 = vz_targ_abs - float(v_free[2, n])

        k_xy_int = n
        if self.cfg.use_v82_mode and (not relaxed):
            if not moving_deck:
                if alt_rel >= 22.0 and r_xy_0 < 48.0 and v_xy_0 > 2.5:
                    k_xy_int = n - 4
                elif alt_rel >= 16.0 and (r_xy_0 > 2.5 or v_xy_0 > 2.0):
                    k_xy_int = n - 3
            else:
                if (
                    24.0 <= alt_rel <= 70.0
                    and v_app_0 > 6.8
                    and brk_ratio_0 > 0.95
                    and r_xy_0 < 0.42 * v_app_0 * tf
                ):
                    k_xy_int = n - 4
                elif (
                    18.0 <= alt_rel <= 65.0
                    and v_xy_0 > 5.5
                    and (brk_ratio_0 > 0.72 or r_xy_0 < 18.0)
                ):
                    k_xy_int = n - 3
                elif (
                    12.0 <= alt_rel <= 55.0 and (v_xy_0 > 3.8 or (r_xy_0 > 3.0 and alt_rel <= 30.0))
                ) or (alt_rel >= 18.0 and (r_xy_0 > 2.2 or v_xy_0 > 1.6)):
                    k_xy_int = n - 2
        axy0 = mp[k_xy_int, :].copy()
        axy1 = mv[k_xy_int, :].copy()
        yxy0 = np.zeros(m, dtype=np.float64)
        yxy1 = np.zeros(m, dtype=np.float64)
        sxy_i00 = sxy_i01 = sxy_i11 = 0.0
        bxy0 = (0.0, 0.0)
        bxy1 = (0.0, 0.0)
        if self.cfg.use_v82_mode:
            yxy0 = self._cholesky_solve(l_xy, axy0)
            yxy1 = self._cholesky_solve(l_xy, axy1)
            reg_p = tf2 / (350.0 if relaxed else 950.0)
            reg_v = 0.012 if relaxed else 0.0020
            sx00 = reg_p + float(np.dot(axy0, yxy0))
            sx01 = float(np.dot(axy0, yxy1))
            sx11 = reg_v + float(np.dot(axy1, yxy1))
            det_xy = sx00 * sx11 - sx01 * sx01
            if abs(det_xy) < 1e-18 or not isfinite(det_xy):
                return None, 0, 1e9, None, rho_u
            inv_det_xy = 1.0 / det_xy
            sxy_i00 = sx11 * inv_det_xy
            sxy_i01 = -sx01 * inv_det_xy
            sxy_i11 = sx00 * inv_det_xy
            dt_rem_xy = float(n - k_xy_int) * dt
            bxy0 = (
                -float(v_targ[0]) * dt_rem_xy - float(p_free[0, k_xy_int]),
                -float(v_targ[1]) * dt_rem_xy - float(p_free[1, k_xy_int]),
            )
            bxy1 = (
                float(v_targ[0]) - float(v_free[0, k_xy_int]),
                float(v_targ[1]) - float(v_free[1, k_xy_int]),
            )

        lin_xy_base = np.zeros((2, m), dtype=np.float64)
        if not self.cfg.use_v82_mode:
            for ax in range(2):
                ep = 0.0 - float(p_free[ax, n])
                ev = float(v_targ[ax]) - float(v_free[ax, n])
                lin_xy_base[ax, :] = wp_xy * mp[n, :] * ep + wv_xy * mv[n, :] * ev
        elif w_cp_base > 0.0 or w_cv_base > 0.0:
            for ax in range(2):
                for kc in range(1, n):
                    fk = kc / n
                    wp_k = w_cp_base * (fk * fk * fk)
                    wv_k = w_cv_base * (0.44 * w_v_early + (1.0 - 0.44 * w_v_early) * (fk * fk))
                    p_targ_kc = -float(v_targ[ax]) * float(n - kc) * dt
                    lin_xy_base[ax, :] += wp_k * mp[kc, :] * (
                        p_targ_kc - float(p_free[ax, kc])
                    ) + wv_k * mv[kc, :] * (float(v_targ[ax]) - float(v_free[ax, kc]))
        m0_fl = max(mass0_kg, 100.0)
        a_min_fl = t_min_n / m0_fl
        a_max_fl = t_max_n / m0_fl
        a_fl_tgt = _clamp(
            gravity_m_s2 + 3.4, a_min_fl + 0.4, max(a_min_fl + 0.5, a_max_fl - 3.0)
        )
        lin_z_fuel = np.array(
            [
                (-w_fuel_eff * (0.5 if (i == 0 or i == m - 1) else 1.0) * dt)
                + (
                    0.70 * ((i - k_vert + 1) / max(n - k_vert + 1, 1)) * a_fl_tgt
                    if (self.cfg.use_v82_mode and i >= k_vert)
                    else 0.0
                )
                for i in range(m)
            ],
            dtype=np.float64,
        )

        m0 = max(mass0_kg, 100.0)
        m_dry = max(dry_mass_kg, 50.0)
        alpha_isp = 1.0 / max(isp_eff_s * G0, 100.0)
        u = np.zeros((3, m), dtype=np.float64)
        w = np.zeros((3, m), dtype=np.float64)
        lam_u = np.zeros((3, m), dtype=np.float64)
        s_p = np.zeros((3, m), dtype=np.float64)
        lam_p = np.zeros((3, m), dtype=np.float64)

        a_nom_z = _clamp(
            gravity_m_s2 + (max(-v0[2], 0.5) - abs(v_touchdown_m_s)) / tf,
            t_min_n / m0,
            t_max_n / m0,
        )
        prev = self.last_valid_solution
        dt_el_ws = max(0.0, time_s - prev.plan_start_s) if prev is not None else 0.0
        lam_rho_sc = (
            self.last_rho_u / rho_u
            if (self.cfg.use_v82_mode and self.last_lam_u is not None and rho_u > 1e-9)
            else 0.0
        )
        for k in range(m):
            ux_i, uy_i, uz_i = 0.0, 0.0, a_nom_z
            lx_i, ly_i, lz_i = 0.0, 0.0, 0.0
            if prev is not None and prev.flight_time_s > 0.5 and prev.dt_s > 1e-4:
                t_ws = _clamp(dt_el_ws + k * dt, 0.0, prev.flight_time_s - 1e-6)
                n_prev = len(prev.pos_enu_m) - 1
                idx0 = max(0, min(n_prev - 1, int(t_ws / prev.dt_s)))
                frac_ws = _clamp((t_ws - idx0 * prev.dt_s) / prev.dt_s, 0.0, 1.0)
                i1 = idx0 + 1 if (prev.is_foh and idx0 + 1 < len(prev.accel_enu_m_s2)) else idx0
                a0 = prev.accel_enu_m_s2[idx0]
                a1 = prev.accel_enu_m_s2[i1]
                ux_i = a0[0] + frac_ws * (a1[0] - a0[0])
                uy_i = a0[1] + frac_ws * (a1[1] - a0[1])
                uz_i = a0[2] + frac_ws * (a1[2] - a0[2])
                if lam_rho_sc > 0.0 and self.last_lam_u is not None:
                    l_prev = self.last_lam_u
                    lx_i = lam_rho_sc * (
                        float(l_prev[0, idx0])
                        + frac_ws * (float(l_prev[0, i1]) - float(l_prev[0, idx0]))
                    )
                    ly_i = lam_rho_sc * (
                        float(l_prev[1, idx0])
                        + frac_ws * (float(l_prev[1, i1]) - float(l_prev[1, idx0]))
                    )
                    lz_i = lam_rho_sc * (
                        float(l_prev[2, idx0])
                        + frac_ws * (float(l_prev[2, i1]) - float(l_prev[2, idx0]))
                    )
            u[0, k], u[1, k], u[2, k] = ux_i, uy_i, uz_i
            w[0, k], w[1, k], w[2, k] = ux_i, uy_i, uz_i
            lam_u[0, k], lam_u[1, k], lam_u[2, k] = lx_i, ly_i, lz_i
            for ax in range(3):
                s_p[ax, k] = p_free[ax, k]

        m_nodes = np.zeros(m, dtype=np.float64)
        m_nodes[0] = m0
        for k in range(n):
            un0 = sqrt(float(u[0, k] ** 2 + u[1, k] ** 2 + u[2, k] ** 2))
            un1 = sqrt(float(u[0, k + 1] ** 2 + u[1, k + 1] ** 2 + u[2, k + 1] ** 2))
            m_nodes[k + 1] = max(
                m_dry, float(m_nodes[k]) * exp(-alpha_isp * 0.5 * (un0 + un1) * dt)
            )

        for k in range(1, n):
            for ax in range(3):
                pk = float(p_free[ax, k])
                for j in range(k + 1):
                    pk += float(mp[k, j] * u[ax, j])
                s_p[ax, k] = pk

        tan_gs = tan(radians(self.cfg.glide_slope_max_deg))
        total_iters = 0
        last_pass_converged = False
        for pass_idx in range(2):
            a_min_k = np.array([t_min_n / max(float(m_nodes[k]), m_dry) for k in range(m)])
            a_max_k = np.array(
                [
                    max(float(a_min_k[k]) + 0.1, t_max_n / max(float(m_nodes[k]), m_dry))
                    for k in range(m)
                ],
                dtype=np.float64,
            )
            if self.cfg.use_v82_mode:
                max_it_pass = (
                    max(self.cfg.admm_iters_pass0, 85)
                    if pass_idx == 0
                    else max(self.cfg.admm_iters_pass1, 95)
                )
            else:
                max_it_pass = (
                    self.cfg.admm_iters_pass0 if pass_idx == 0 else self.cfg.admm_iters_pass1
                )
            min_it_exit = 5 if self.cfg.use_v82_mode else 12
            alpha_or = 1.60 if self.cfg.use_v82_mode else 1.0
            tol_res = 2.5e-2 if self.cfg.use_v82_mode else 1.5e-2
            pass_conv = False
            for it in range(max_it_pass):
                total_iters += 1
                for ax in range(2):
                    rhs = np.zeros(m, dtype=np.float64)
                    for i in range(m):
                        gs_r = 0.0
                        for k in range(1, n):
                            gs_r += float(mp[k, i]) * float(
                                s_p[ax, k] - lam_p[ax, k] - p_free[ax, k]
                            )
                        rhs[i] = (
                            float(lin_xy_base[ax, i])
                            + rho_u * float(w[ax, i] - lam_u[ax, i])
                            + rho_p * gs_r
                        )
                    if self.cfg.use_v82_mode:
                        u_unc_xy = self._cholesky_solve(l_xy, rhs)
                        r0_xy = float(np.dot(axy0, u_unc_xy)) - bxy0[ax]
                        r1_xy = float(np.dot(axy1, u_unc_xy)) - bxy1[ax]
                        nu0_xy = sxy_i00 * r0_xy + sxy_i01 * r1_xy
                        nu1_xy = sxy_i01 * r0_xy + sxy_i11 * r1_xy
                        u[ax, :] = u_unc_xy - nu0_xy * yxy0 - nu1_xy * yxy1
                    else:
                        u[ax, :] = self._cholesky_solve(l_xy, rhs)

                rhs_z = np.zeros(m, dtype=np.float64)
                for i in range(m):
                    gs_r = 0.0
                    for k in range(1, n):
                        gs_r += float(mp[k, i]) * float(s_p[2, k] - lam_p[2, k] - p_free[2, k])
                    rhs_z[i] = (
                        float(lin_z_fuel[i]) + rho_u * float(w[2, i] - lam_u[2, i]) + rho_p * gs_r
                    )
                u_unc = self._cholesky_solve(l_z, rhs_z)
                r0 = float(np.dot(az0, u_unc)) - bz0
                r1 = float(np.dot(az1, u_unc)) - bz1
                nu0 = si00 * r0 + si01 * r1
                nu1 = si01 * r0 + si11 * r1
                u[2, :] = u_unc - nu0 * yz0 - nu1 * yz1

                max_prim_u = 0.0
                max_dual_u = 0.0
                for k in range(m):
                    use_deck_axis = (
                        moving_deck
                        and (k >= k_vert)
                        and (
                            (not self.cfg.use_v82_mode)
                            or alt_rel <= 12.0
                            or (v_xy_0 < 2.2 and r_xy_0 < 4.0)
                        )
                    )
                    ax_nx, ax_ny, ax_nz = (nx_h, ny_h, nz_h) if use_deck_axis else (0.0, 0.0, 1.0)
                    uh0 = alpha_or * float(u[0, k]) + (1.0 - alpha_or) * float(w[0, k])
                    uh1 = alpha_or * float(u[1, k]) + (1.0 - alpha_or) * float(w[1, k])
                    uh2 = alpha_or * float(u[2, k]) + (1.0 - alpha_or) * float(w[2, k])
                    w_new = self._project_thrust_cone(
                        uh0 + float(lam_u[0, k]),
                        uh1 + float(lam_u[1, k]),
                        uh2 + float(lam_u[2, k]),
                        float(a_min_k[k]),
                        float(a_max_k[k]),
                        float(theta_lim[k]),
                        ax_nx,
                        ax_ny,
                        ax_nz,
                    )
                    u_hat_v = (uh0, uh1, uh2)
                    for ax in range(3):
                        dw = abs(w_new[ax] - float(w[ax, k]))
                        if dw > max_dual_u:
                            max_dual_u = dw
                        w[ax, k] = w_new[ax]
                        ru_true = abs(float(u[ax, k]) - w_new[ax])
                        if ru_true > max_prim_u:
                            max_prim_u = ru_true
                        lam_u[ax, k] += u_hat_v[ax] - w_new[ax]

                for k in range(1, n):
                    pk0 = float(p_free[0, k])
                    pk1 = float(p_free[1, k])
                    pk2 = float(p_free[2, k])
                    for j in range(k + 1):
                        mp_kj = float(mp[k, j])
                        pk0 += mp_kj * float(u[0, j])
                        pk1 += mp_kj * float(u[1, j])
                        pk2 += mp_kj * float(u[2, j])
                    pkh0 = alpha_or * pk0 + (1.0 - alpha_or) * float(s_p[0, k])
                    pkh1 = alpha_or * pk1 + (1.0 - alpha_or) * float(s_p[1, k])
                    pkh2 = alpha_or * pk2 + (1.0 - alpha_or) * float(s_p[2, k])
                    sp_new = self._project_glideslope_cone(
                        pkh0 + float(lam_p[0, k]),
                        pkh1 + float(lam_p[1, k]),
                        pkh2 + float(lam_p[2, k]),
                        z_targ_abs,
                        tan_gs,
                        self.cfg.pad_margin_m,
                    )
                    s_p[0, k], s_p[1, k], s_p[2, k] = sp_new
                    lam_p[0, k] += pkh0 - sp_new[0]
                    lam_p[1, k] += pkh1 - sp_new[1]
                    lam_p[2, k] += pkh2 - sp_new[2]

                if it >= min_it_exit and max_prim_u < tol_res and max_dual_u < tol_res:
                    pass_conv = True
                    break
            if pass_idx == 1:
                last_pass_converged = pass_conv

            m_nodes[0] = m0
            for k in range(n):
                wn0 = sqrt(float(w[0, k] ** 2 + w[1, k] ** 2 + w[2, k] ** 2))
                wn1 = sqrt(float(w[0, k + 1] ** 2 + w[1, k + 1] ** 2 + w[2, k + 1] ** 2))
                m_nodes[k + 1] = max(
                    m_dry, float(m_nodes[k]) * exp(-alpha_isp * 0.5 * (wn0 + wn1) * dt)
                )

        pos_list: list[tuple[float, float, float]] = [pos0]
        vel_list: list[tuple[float, float, float]] = [v0]
        u_list: list[tuple[float, float, float]] = [
            (float(w[0, 0]), float(w[1, 0]), float(w[2, 0]))
        ]
        for k in range(n):
            uk = u_list[k]
            uk1 = (float(w[0, k + 1]), float(w[1, k + 1]), float(w[2, k + 1]))
            u_list.append(uk1)
            dk = (float(a_ext[k, 0]), float(a_ext[k, 1]), float(a_ext[k, 2]) - gravity_m_s2)
            pk_prev = pos_list[k]
            vk_prev = vel_list[k]
            vk1 = (
                vk_prev[0] + 0.5 * dt * (uk[0] + uk1[0]) + dt * dk[0],
                vk_prev[1] + 0.5 * dt * (uk[1] + uk1[1]) + dt * dk[1],
                vk_prev[2] + 0.5 * dt * (uk[2] + uk1[2]) + dt * dk[2],
            )
            pk1 = (
                pk_prev[0]
                + dt * vk_prev[0]
                + (dt2 / 3.0) * uk[0]
                + (dt2 / 6.0) * uk1[0]
                + 0.5 * dt2 * dk[0],
                pk_prev[1]
                + dt * vk_prev[1]
                + (dt2 / 3.0) * uk[1]
                + (dt2 / 6.0) * uk1[1]
                + 0.5 * dt2 * dk[1],
                pk_prev[2]
                + dt * vk_prev[2]
                + (dt2 / 3.0) * uk[2]
                + (dt2 / 6.0) * uk1[2]
                + 0.5 * dt2 * dk[2],
            )
            vel_list.append(vk1)
            pos_list.append(pk1)

        z_err = abs(pos_list[n][2] - z_targ_abs)
        vz_err = abs(vel_list[n][2] - vz_targ_abs)
        xy_err = hypot(pos_list[n][0] - ox, pos_list[n][1] - oy)
        fuel_ok = float(m_nodes[n]) >= m_dry - 1.0
        finite_ok = isfinite(z_err) and isfinite(vz_err) and isfinite(xy_err)
        mono_ok = True
        if self.cfg.use_v82_mode:
            for k in range(1, n):
                vz_k = vel_list[k][2]
                vz_rel_k = vz_k - float(v_targ[2])
                if vz_k > 0.05 or vz_rel_k > 0.02:
                    mono_ok = False
                    break
        z_tol = 4.2 if relaxed else 2.5
        vz_tol = 2.8 if relaxed else 1.8
        if not (finite_ok and fuel_ok and mono_ok and z_err <= z_tol and vz_err <= vz_tol):
            return None, total_iters, xy_err, None, rho_u

        sol = GfoldAdmmSolution(
            feasible=True,
            is_foh=True,
            lossless_ok=True,
            status="optimal_foh_admm",
            iterations=total_iters,
            solve_ms=0.0,
            plan_start_s=time_s,
            flight_time_s=tf,
            dt_s=dt,
            k_vert=k_vert,
            lossless_ratio_0=1.0,
            times_s=tuple(k * dt for k in range(m)),
            pos_enu_m=tuple(pos_list),
            vel_enu_m_s=tuple(vel_list),
            accel_enu_m_s2=tuple(u_list),
            mass_kg=tuple(float(m_nodes[k]) for k in range(m)),
            fuel_burned_kg=max(0.0, m0 - float(m_nodes[n])),
            converged=last_pass_converged,
        )
        return sol, total_iters, xy_err, lam_u, rho_u

    def solve(
        self,
        *,
        time_s: float,
        pos0_enu_m: tuple[float, float, float],
        vel0_enu_m_s: tuple[float, float, float],
        mass0_kg: float,
        dry_mass_kg: float,
        t_min_n: float,
        t_max_n: float,
        isp_eff_s: float = 325.0,
        gravity_m_s2: float = G0,
        v_touchdown_m_s: float = 0.50,
        a_aero_now_enu_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ground_effect_coeff: float = 0.06,
        z_target_m: float = 0.0,
        p_target_enu_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        v_target_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
        n_target_enu: tuple[float, float, float] = (0.0, 0.0, 1.0),
        deck_probes: Sequence[
            tuple[
                float,
                tuple[float, float, float],
                tuple[float, float, float],
                tuple[float, float, float],
            ]
        ]
        | None = None,
        wave_sync_weight: float = 0.0,
    ) -> GfoldAdmmSolution | None:
        t0 = perf_counter()
        self.total_solves += 1
        self.last_solve_time_s = time_s

        use_probes = deck_probes is not None and len(deck_probes) > 0
        z_deck_ref = (
            float(deck_probes[0][1][2])
            if use_probes and deck_probes is not None
            else float(p_target_enu_m[2])
        )
        z_targ_abs = z_deck_ref + z_target_m
        z0 = max(float(pos0_enu_m[2]), z_targ_abs + 1.0)
        dz = max(z0 - z_targ_abs, 1.0)
        vz_down = max(-float(vel0_enu_m_s[2]), 0.5)
        m0 = max(mass0_kg, 100.0)
        a_max_net = max(t_max_n / m0 - gravity_m_s2, 1.5)
        t_kin = 2.0 * dz / (vz_down + max(abs(v_touchdown_m_s), 0.2))
        t_prop_max = max(m0 - dry_mass_kg, 25.0) * isp_eff_s * G0 / max(t_min_n, 1.0)
        ox_ref = (
            float(deck_probes[0][1][0])
            if use_probes and deck_probes is not None
            else float(p_target_enu_m[0])
        )
        oy_ref = (
            float(deck_probes[0][1][1])
            if use_probes and deck_probes is not None
            else float(p_target_enu_m[1])
        )
        r_xy_ref = hypot(float(pos0_enu_m[0]) - ox_ref, float(pos0_enu_m[1]) - oy_ref)
        tf_lat_extra = (
            (_clamp((r_xy_ref - 15.0) / 12.0, 0.0, 7.5) if r_xy_ref > 15.0 else 0.0)
            if self.cfg.use_v82_mode
            else (_clamp((r_xy_ref - 40.0) / 25.0, 0.0, 12.0) if r_xy_ref > 40.0 else 0.0)
        )
        u_dz = _clamp((dz - 30.0) / 45.0, 0.0, 1.0)
        w_hi_dz = u_dz * u_dz * (3.0 - 2.0 * u_dz)
        if self.cfg.use_v82_mode:
            dv_z = max(vz_down - abs(v_touchdown_m_s), 0.5)
            a_min_z_net = t_min_n / m0 - gravity_m_s2
            tf_hi_mono = (1.03 * dv_z / a_min_z_net) if a_min_z_net > 0.25 else 34.0
            asds_crawl_guard = use_probes and dz > 14.0 and vz_down < 4.5 and r_xy_ref < 14.0
            tf_hi_crawl = (
                (sqrt(0.85 * 0.85 + 2.0 * 0.65 * dz) - 0.85) / 0.65
                if asds_crawl_guard
                else 34.0
            )
            k_hi_v82 = 1.45 + 0.45 * _smoothstep((r_xy_ref - 12.0) / 24.0)
            tf_lat_eff = tf_lat_extra
            tf_span_min = 0.80
            t_kin_lo = (
                min(t_kin, tf_hi_crawl) if (asds_crawl_guard and a_min_z_net < -0.1) else t_kin
            )
            tf_lo = max(0.85, max(dv_z / a_max_net, 0.78 * t_kin_lo))
            tf_hi = max(
                tf_lo + tf_span_min,
                min(
                    34.0,
                    tf_hi_crawl,
                    0.98 * t_prop_max,
                    tf_hi_mono,
                    k_hi_v82 * t_kin + tf_lat_eff,
                ),
            )
        else:
            tf_lo = max(1.0, max((vz_down - abs(v_touchdown_m_s)) / a_max_net, 0.80 * t_kin))
            tf_hi = max(tf_lo + 1.0, min(48.0, 0.98 * t_prop_max, 1.35 * t_kin + tf_lat_extra))
        k_vert = self._compute_k_vert(z0 - z_deck_ref, z_target_m, z_deck_ref)

        h_aero_gain = 0.0 if self.cfg.use_v82_mode else self.cfg.horiz_aero_decay_gain
        a_ext = np.zeros((self.K_N, 3), dtype=np.float64)
        for k in range(self.K_N):
            s_mid = (k + 0.5) / self.K_N
            frac = 1.0 - s_mid
            exp_h = exp(-2.5 * s_mid)
            a_ext[k, 0] = h_aero_gain * float(a_aero_now_enu_m_s2[0]) * exp_h
            a_ext[k, 1] = h_aero_gain * float(a_aero_now_enu_m_s2[1]) * exp_h
            az_e = float(a_aero_now_enu_m_s2[2]) * (frac * frac)
            h_est = z_target_m + dz * (frac * frac)
            if ground_effect_coeff > 0.0 and h_est < 15.0:
                w_ge = 1.0 if h_est <= 12.0 else (15.0 - h_est) / 3.0
                az_e += w_ge * ground_effect_coeff * (t_min_n / m0) * exp(-max(h_est, 0.0) / 3.744)
            a_ext[k, 2] = az_e

        a_wind_lat_m = hypot(float(a_aero_now_enu_m_s2[0]), float(a_aero_now_enu_m_s2[1]))
        w_wind_asds = _smoothstep((a_wind_lat_m - 0.65) / 0.55) * (
            1.0 - _smoothstep((dz - 140.0) / 80.0)
        )
        w_far_asds = max(
            _smoothstep((r_xy_ref - 90.0) / 40.0),
            _smoothstep((r_xy_ref / max(dz, 30.0) - 0.28) / 0.18),
            w_wind_asds,
        )
        k_nom_v82 = (
            (1.00 + 0.14 * w_hi_dz)
            if z_target_m > 1.0
            else (
                1.14
                + (
                    (0.21 * w_far_asds)
                    if use_probes
                    else (0.06 * w_far_asds + 0.16 * w_wind_asds)
                )
                * _smoothstep((dz - 28.0) / 32.0)
            )
        )
        t_nom_v82 = _clamp(k_nom_v82 * t_kin, tf_lo, tf_hi)
        best: GfoldAdmmSolution | None = None
        best_lam_u: NDArray[np.float64] | None = None
        best_rho_u = 22.0
        best_score = 1e18
        best_xy_err = 1e18
        max_it = 0

        def _try(
            tf_v: float,
            pt: tuple[float, float, float],
            vt: tuple[float, float, float],
            nt: tuple[float, float, float],
            wpen: float,
            mdeck: bool,
            relaxed: bool = False,
        ) -> None:
            nonlocal best, best_lam_u, best_rho_u, best_score, best_xy_err, max_it
            sol_i, it_i, xy_err, lam_i, rho_i = self._solve_fixed_tf(
                tf_v,
                time_s,
                pos0_enu_m,
                vel0_enu_m_s,
                mass0_kg,
                dry_mass_kg,
                t_min_n,
                t_max_n,
                isp_eff_s,
                gravity_m_s2,
                v_touchdown_m_s,
                z_target_m,
                mdeck,
                k_vert,
                a_ext,
                pt,
                vt,
                nt,
                a_aero_now_enu_m_s2=a_aero_now_enu_m_s2,
                relaxed=relaxed,
            )
            if it_i > max_it:
                max_it = it_i
            if sol_i is not None:
                dtf_kin = sol_i.flight_time_s - t_nom_v82
                if self.cfg.use_v82_mode:
                    sc = (
                        sol_i.fuel_burned_kg
                        + wpen
                        + 8.0 * dtf_kin * dtf_kin
                        + 160.0 * xy_err
                        + 40.0 * xy_err * xy_err
                        + (0.0 if sol_i.converged else 120.0)
                    )
                else:
                    sc = sol_i.fuel_burned_kg + wpen + 80.0 * xy_err + 25.0 * xy_err * xy_err
                if best is None or sc < best_score:
                    best = sol_i
                    best_lam_u = lam_i
                    best_rho_u = rho_i
                    best_score = sc
                    best_xy_err = xy_err

        if use_probes and deck_probes is not None:
            w_sync = max(0.0, float(wave_sync_weight))
            np_max = 9 if self.cfg.use_v82_mode else 5
            w_dt_rank = 10.0 if self.cfg.use_v82_mode else 12.0
            t_ref_rk = t_nom_v82 if self.cfg.use_v82_mode else t_kin
            ranked = []
            for tf_p, p_p, v_p, n_p in deck_probes[:np_max]:
                tf_cl = _clamp(float(tf_p), tf_lo, tf_hi * 1.15)
                sin_tilt = hypot(float(n_p[0]), float(n_p[1]))
                w_pen = w_sync * (abs(float(v_p[2])) + 2.5 * sin_tilt)
                ranked.append(
                    (w_pen + w_dt_rank * abs(tf_cl - t_ref_rk), w_pen, tf_cl, p_p, v_p, n_p)
                )
            ranked.sort(key=lambda item: item[0])
            n_try = 3
            for _, w_pen, tf_cl, p_p, v_p, n_p in ranked[:n_try]:
                _try(tf_cl, p_p, v_p, n_p, w_pen, True)
            if self.cfg.use_v82_mode and (best is None or best_xy_err > 0.35):
                for _, w_pen, tf_cl, p_p, v_p, n_p in ranked[n_try:]:
                    if best is not None and tf_cl <= best.flight_time_s + 0.25:
                        continue
                    _try(tf_cl, p_p, v_p, n_p, w_pen, True)
                    if best is not None and best_xy_err <= 0.25:
                        break
                if (
                    best is not None
                    and best_xy_err > 0.50
                    and tf_hi > best.flight_time_s + 0.40
                ):
                    _, p_hi, v_hi, n_hi = deck_probes[min(len(deck_probes), np_max) - 1]
                    w_pen_hi = w_sync * (
                        abs(float(v_hi[2])) + 2.5 * hypot(float(n_hi[0]), float(n_hi[1]))
                    )
                    _try(tf_hi, p_hi, v_hi, n_hi, w_pen_hi, True)
            if best is None:
                _, w_pen, _, p_p, v_p, n_p = ranked[0]
                _try(_clamp(t_kin, tf_lo, tf_hi), p_p, v_p, n_p, w_pen, True)
            if best is None:
                _, w_pen, _, p_p, v_p, n_p = ranked[0]
                _try(0.5 * (tf_lo + tf_hi), p_p, v_p, n_p, w_pen, True)
            if best is None:
                _, w_pen, _, p_p, v_p, n_p = ranked[0]
                _try(
                    _clamp(tf_hi * 1.12, tf_lo, tf_hi * 1.25),
                    p_p,
                    v_p,
                    n_p,
                    w_pen,
                    True,
                    relaxed=True,
                )
            if best is None:
                _, w_pen, _, p_p, v_p, n_p = ranked[0]
                _try(_clamp(t_kin, tf_lo, tf_hi), p_p, v_p, n_p, w_pen, True, relaxed=True)
        elif self.last_valid_solution is not None:
            dt_el = max(0.0, time_s - self.last_valid_solution.plan_start_s)
            tf_pred = self.last_valid_solution.flight_time_s - dt_el
            t_tgt_rtls = t_nom_v82 if self.cfg.use_v82_mode else t_kin
            w_pred_tf = 0.85 if (self.cfg.use_v82_mode and z_target_m > 1.0) else 0.50
            tf_c = _clamp(w_pred_tf * tf_pred + (1.0 - w_pred_tf) * t_tgt_rtls, tf_lo, tf_hi)
            _try(tf_c, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
            if best is not None:
                if self.cfg.use_v82_mode:
                    dt_nbr_v82 = 0.75 * w_hi_dz
                    tf_nbr = (
                        _clamp(tf_c + dt_nbr_v82, tf_lo, tf_hi)
                        if (best_xy_err > 0.8 and dt_nbr_v82 > 0.15)
                        else t_nom_v82
                    )
                else:
                    tf_nbr = (
                        _clamp(tf_c + 0.80, tf_lo, tf_hi)
                        if best_xy_err > 1.0
                        else _clamp(tf_c - 0.35, tf_lo, tf_hi)
                    )
                if abs(tf_nbr - tf_c) > (0.15 if self.cfg.use_v82_mode else 0.10):
                    _try(tf_nbr, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
                if self.cfg.use_v82_mode and best is not None and best_xy_err > 0.35:
                    tf_esc = _clamp(tf_c + 1.25, tf_lo, tf_hi)
                    if tf_esc > best.flight_time_s + 0.20:
                        _try(tf_esc, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
                    if best_xy_err > 0.45 and tf_hi > best.flight_time_s + 0.35:
                        _try(tf_hi, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
            else:
                if self.cfg.use_v82_mode:
                    _try(t_nom_v82, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
                if best is None:
                    _try(
                        0.5 * (tf_lo + tf_hi),
                        p_target_enu_m,
                        v_target_enu_m_s,
                        n_target_enu,
                        0.0,
                        False,
                    )
                if best is None:
                    _try(
                        _clamp(tf_lo + 0.78 * (tf_hi - tf_lo), tf_lo, tf_hi),
                        p_target_enu_m,
                        v_target_enu_m_s,
                        n_target_enu,
                        0.0,
                        False,
                    )
                if best is None:
                    _try(
                        t_nom_v82
                        if self.cfg.use_v82_mode
                        else _clamp(tf_hi * 1.10, tf_lo, tf_hi * 1.25),
                        p_target_enu_m,
                        v_target_enu_m_s,
                        n_target_enu,
                        0.0,
                        False,
                        relaxed=True,
                    )
        else:
            tf_0 = t_nom_v82 if self.cfg.use_v82_mode else (tf_lo + 0.42 * (tf_hi - tf_lo))
            _try(tf_0, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
            _try(
                tf_lo + (0.65 if self.cfg.use_v82_mode else 0.72) * (tf_hi - tf_lo),
                p_target_enu_m,
                v_target_enu_m_s,
                n_target_enu,
                0.0,
                False,
            )
            if (
                self.cfg.use_v82_mode
                and best is not None
                and best_xy_err > 0.35
                and tf_hi > best.flight_time_s + 0.35
            ):
                _try(tf_hi, p_target_enu_m, v_target_enu_m_s, n_target_enu, 0.0, False)
            if self.cfg.use_v82_mode and best is None:
                _try(
                    t_nom_v82,
                    p_target_enu_m,
                    v_target_enu_m_s,
                    n_target_enu,
                    0.0,
                    False,
                    relaxed=True,
                )

        total_ms = (perf_counter() - t0) * 1000.0
        self.max_solve_ms = max(self.max_solve_ms, total_ms)
        self.max_iterations = max(self.max_iterations, max_it)
        if best is not None:
            self.total_valid_solves += 1
            if best.converged:
                self.total_converged_solves += 1
            self.last_valid_solve_time_s = time_s
            self.prev_valid_solution = self.last_valid_solution
            self.blend_start_time_s = time_s
            self.last_valid_solution = GfoldAdmmSolution(
                feasible=best.feasible,
                is_foh=True,
                lossless_ok=True,
                status=best.status,
                iterations=max_it,
                solve_ms=total_ms,
                plan_start_s=time_s,
                flight_time_s=best.flight_time_s,
                dt_s=best.dt_s,
                k_vert=best.k_vert,
                lossless_ratio_0=1.0,
                times_s=best.times_s,
                pos_enu_m=best.pos_enu_m,
                vel_enu_m_s=best.vel_enu_m_s,
                accel_enu_m_s2=best.accel_enu_m_s2,
                mass_kg=best.mass_kg,
                fuel_burned_kg=best.fuel_burned_kg,
                converged=best.converged,
            )
            if self.cfg.use_v82_mode and best_lam_u is not None:
                self.last_lam_u = best_lam_u
                self.last_rho_u = best_rho_u
            return self.last_valid_solution
        return None

    @staticmethod
    def _eval_sol(
        sol: GfoldAdmmSolution, time_s: float, lead_time_s: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
        t_q = (time_s - sol.plan_start_s) + lead_time_s
        if t_q < 0.0:
            t_q = 0.0
        if t_q >= sol.flight_time_s:
            return None
        n = len(sol.pos_enu_m) - 1
        dt = max(sol.dt_s, 1e-6)
        k = min(n - 1, max(0, int(t_q / dt)))
        tau = _clamp((t_q - k * dt) / dt, 0.0, 1.0)
        p0 = np.asarray(sol.pos_enu_m[k], dtype=np.float64)
        p1 = np.asarray(sol.pos_enu_m[k + 1], dtype=np.float64)
        v0 = np.asarray(sol.vel_enu_m_s[k], dtype=np.float64)
        v1 = np.asarray(sol.vel_enu_m_s[k + 1], dtype=np.float64)
        a0 = np.asarray(sol.accel_enu_m_s2[k], dtype=np.float64)
        a1 = (
            np.asarray(sol.accel_enu_m_s2[k + 1], dtype=np.float64)
            if (sol.is_foh and k + 1 < len(sol.accel_enu_m_s2))
            else a0
        )
        # Cubic Hermite position & linear FOH acceleration interpolation
        t2 = tau * tau
        t3 = t2 * tau
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + tau
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        p_ref = h00 * p0 + h10 * dt * v0 + h01 * p1 + h11 * dt * v1
        v_ref = v0 + tau * (v1 - v0)
        a_ref = a0 + tau * (a1 - a0)
        return p_ref, v_ref, a_ref

    def sample_reference(
        self, time_s: float, *, extra_lead_s: float = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
        """Query FOH lead-compensated `(p_ref, v_ref, a_ref)` with 0.15 s replan crossfade."""
        sol = self.last_valid_solution
        if sol is None or (time_s - self.last_valid_solve_time_s) > self.cfg.max_fallback_hold_s:
            return None
        lead_tot = self.cfg.lead_time_s + extra_lead_s
        cur = self._eval_sol(sol, time_s, lead_tot)
        if cur is None:
            return None
        if self.prev_valid_solution is not None:
            el_b = time_s - self.blend_start_time_s
            if 0.0 <= el_b < 0.15:
                prev = self._eval_sol(self.prev_valid_solution, time_s, lead_tot)
                if prev is not None:
                    w = _smoothstep(el_b / 0.15)
                    return (
                        (1.0 - w) * prev[0] + w * cur[0],
                        (1.0 - w) * prev[1] + w * cur[1],
                        (1.0 - w) * prev[2] + w * cur[2],
                    )
        return cur
