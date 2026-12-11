"""Vectorized Causal 6DOF-Attitude-Lagged Terminal Landing Environment for DM100 3D v3.0.0.

Zero Sim-to-Sim observation gap:
  - Produces the EXACT 24-dim causal observation vector `build_terminal_rl_obs()` used inside
    `cpp/include/dm100/fsw/mlp_policy.hpp` and `src/dm100_3d/gnc/guidance_3d.py`.
  - Uses DM100 3D booster mass, propulsion (1-engine 79.7–221.4 kN, Isp=325 s), drag, Dryden
    turbulence, ground-effect cushion, 2nd-order CSI attitude tracking lag, and 6DOF moving
    ASDS barge dynamics (JONSWAP heave/roll/pitch/velocity).
  - Supports both:
      * `mode="pure_rl"`   : Policy directly commands 3D thrust acceleration (Controller B).
      * `mode="hybrid_cbf"`: Policy outputs bounded residual added to nominal guidance and
                             filtered through exact CBF-QP safety projection (Controller C).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from numpy.typing import NDArray

from dm100_3d.rl.mlp_policy import RL_ACT_DIM, RL_OBS_DIM

G0 = 9.80665


def _smoothstep_vec(x: NDArray[np.float64]) -> NDArray[np.float64]:
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True, slots=True)
class TerminalEnvConfig:
    mode: str = "pure_rl"  # "pure_rl" | "hybrid_cbf"
    n_envs: int = 128
    dt_sim_s: float = 0.02
    action_repeat: int = 5  # 10 Hz RL policy decisions over 50 Hz physics
    max_episode_s: float = 42.0
    asds_prob: float = 0.50
    residual_xy_max_m_s2: float = 1.8
    residual_z_max_m_s2: float = 1.2
    curriculum_scale: float = 1.0  # 0.35 -> 1.0 during training
    seed: int = 30301
    vehicle_preset: str = "dm100_r"  # "dm100_r" (6.65t / 221.4 kN / 332s) | "legacy"
    use_cpp_dykstra_cbf: bool = False


class VectorizedTerminalLandingEnv:
    """Fast NumPy-vectorized batch environment (128+ parallel landings at >30k steps/sec)."""

    def __init__(self, cfg: TerminalEnvConfig | None = None) -> None:
        self.cfg = cfg or TerminalEnvConfig()
        self.n = int(self.cfg.n_envs)
        self.rng = np.random.default_rng(self.cfg.seed)

        # Vehicle constants matching DM100-R v7.0 or legacy DM100VehicleConfig
        if self.cfg.vehicle_preset == "dm100_r":
            self.dry_mass_nom = 6_650.0
            self.t_max_1_nom = 1_550_000.0 / 7.0  # 221,428.6 N
            self.t_min_1_nom = self.t_max_1_nom * 0.36  # 79,714.3 N
            self.isp_s = 332.0
        else:
            self.dry_mass_nom = 6_200.0
            self.t_max_1_nom = 1_550_000.0 / 7.0  # 221,428.6 N
            self.t_min_1_nom = self.t_max_1_nom * 0.36  # 79,714.3 N
            self.isp_s = 325.0
        self.area_ref = pi * (1.55**2)

        # Per-env state arrays
        self.pos = np.zeros((self.n, 3), dtype=np.float64)
        self.vel = np.zeros((self.n, 3), dtype=np.float64)
        self.tilt = np.zeros((self.n, 2), dtype=np.float64)
        self.omega = np.zeros((self.n, 3), dtype=np.float64)
        self.prop_kg = np.zeros(self.n, dtype=np.float64)
        self.dry_mass = np.full(self.n, self.dry_mass_nom, dtype=np.float64)
        self.thr_scale = np.ones(self.n, dtype=np.float64)
        self.drag_scale = np.ones(self.n, dtype=np.float64)
        self.t_s = np.zeros(self.n, dtype=np.float64)

        # Wind & Dryden gust state
        self.wind_mean = np.zeros((self.n, 2), dtype=np.float64)
        self.wind_err = np.zeros((self.n, 2), dtype=np.float64)
        self.gust = np.zeros((self.n, 3), dtype=np.float64)
        self.dryden_sigma = np.zeros(self.n, dtype=np.float64)
        self.a_dist_est = np.zeros((self.n, 3), dtype=np.float64)

        # Moving ASDS barge harmonic wave state (6DOF heave/roll/pitch/surge/sway)
        self.asds_mode = np.zeros(self.n, dtype=bool)
        self.wave_amp_z = np.zeros(self.n, dtype=np.float64)
        self.wave_amp_xy = np.zeros((self.n, 2), dtype=np.float64)
        self.wave_amp_rp = np.zeros((self.n, 2), dtype=np.float64)
        self.wave_omega = np.full(self.n, 0.8, dtype=np.float64)
        self.wave_phase = np.zeros((self.n, 3), dtype=np.float64)

        # Flags & previous action / CBF state
        self.gps_blackout = np.zeros(self.n, dtype=bool)
        self.fdir_fault = np.zeros(self.n, dtype=bool)
        self.prev_act = np.zeros((self.n, RL_ACT_DIM), dtype=np.float64)
        self.prev_u = np.tile(np.array([0.0, 0.0, G0]), (self.n, 1))
        self.prev_td = np.zeros((self.n, 2), dtype=np.float64)
        self.in_vb = np.zeros(self.n, dtype=bool)
        self.prev_dist_pot = np.zeros(self.n, dtype=np.float64)

        self.reset()

    def set_curriculum(self, scale: float) -> None:
        self.cfg = TerminalEnvConfig(
            mode=self.cfg.mode,
            n_envs=self.cfg.n_envs,
            dt_sim_s=self.cfg.dt_sim_s,
            action_repeat=self.cfg.action_repeat,
            max_episode_s=self.cfg.max_episode_s,
            asds_prob=self.cfg.asds_prob,
            residual_xy_max_m_s2=self.cfg.residual_xy_max_m_s2,
            residual_z_max_m_s2=self.cfg.residual_z_max_m_s2,
            curriculum_scale=float(np.clip(scale, 0.25, 1.0)),
            seed=self.cfg.seed,
            vehicle_preset=self.cfg.vehicle_preset,
            use_cpp_dykstra_cbf=self.cfg.use_cpp_dykstra_cbf,
        )

    def _deck_state(
        self, idx: NDArray[np.intp] | slice = slice(None)
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        t = self.t_s[idx]
        w = self.wave_omega[idx]
        ph = self.wave_phase[idx]
        m = self.asds_mode[idx].astype(np.float64)

        s0 = np.sin(w * t + ph[:, 0])
        c0 = np.cos(w * t + ph[:, 0])
        s1 = np.sin(0.87 * w * t + ph[:, 1])
        c1 = np.cos(0.87 * w * t + ph[:, 1])
        s2 = np.sin(1.13 * w * t + ph[:, 2])
        c2 = np.cos(1.13 * w * t + ph[:, 2])

        p_d = np.zeros((t.shape[0], 3), dtype=np.float64)
        v_d = np.zeros((t.shape[0], 3), dtype=np.float64)
        n_d = np.zeros((t.shape[0], 3), dtype=np.float64)
        om_d = np.zeros((t.shape[0], 3), dtype=np.float64)

        p_d[:, 0] = m * self.wave_amp_xy[idx, 0] * s1
        p_d[:, 1] = m * self.wave_amp_xy[idx, 1] * s2
        p_d[:, 2] = m * self.wave_amp_z[idx] * s0

        v_d[:, 0] = m * self.wave_amp_xy[idx, 0] * (0.87 * w) * c1
        v_d[:, 1] = m * self.wave_amp_xy[idx, 1] * (1.13 * w) * c2
        v_d[:, 2] = m * self.wave_amp_z[idx] * w * c0

        roll = m * self.wave_amp_rp[idx, 0] * s1
        pitch = m * self.wave_amp_rp[idx, 1] * s2
        n_d[:, 0] = np.sin(pitch)
        n_d[:, 1] = -np.sin(roll)
        n_d[:, 2] = np.sqrt(np.maximum(0.25, 1.0 - n_d[:, 0] ** 2 - n_d[:, 1] ** 2))

        om_d[:, 0] = m * self.wave_amp_rp[idx, 0] * (0.87 * w) * c1
        om_d[:, 1] = m * self.wave_amp_rp[idx, 1] * (1.13 * w) * c2
        return p_d, v_d, n_d, om_d

    def _reset_indices(self, idx: NDArray[np.intp]) -> None:
        k = idx.shape[0]
        if k == 0:
            return
        sc = self.cfg.curriculum_scale
        self.t_s[idx] = 0.0
        self.asds_mode[idx] = self.rng.random(k) < self.cfg.asds_prob

        # Realistic DM100 single-engine terminal burn handoff (h ~ 450-850 m, vz ~ -45..-105 m/s)
        h0 = self.rng.uniform(280.0 + 220.0 * sc, 520.0 + 340.0 * sc, size=k)
        r0 = self.rng.uniform(0.0, 20.0 + 115.0 * sc, size=k)
        az0 = self.rng.uniform(0.0, 2.0 * pi, size=k)
        self.pos[idx, 0] = r0 * np.cos(az0)
        self.pos[idx, 1] = r0 * np.sin(az0)
        self.pos[idx, 2] = h0

        # Velocity roughly pointing toward pad with dispersion
        v_close = self.rng.uniform(-4.0, 12.0, size=k) * sc
        v_perp = self.rng.normal(0.0, 3.5 * sc, size=k)
        self.vel[idx, 0] = -v_close * np.cos(az0) - v_perp * np.sin(az0)
        self.vel[idx, 1] = -v_close * np.sin(az0) + v_perp * np.cos(az0)
        # Physically reachable 1-engine hoverslam entry speed
        vz_cap = -np.sqrt(np.maximum(400.0, 2.0 * 5.8 * h0))
        self.vel[idx, 2] = np.clip(
            vz_cap * self.rng.uniform(0.68, 0.94, size=k),
            -105.0,
            -35.0,
        )

        self.tilt[idx] = self.rng.normal(0.0, 0.05 * sc, size=(k, 2))
        self.omega[idx] = self.rng.normal(0.0, 0.03 * sc, size=(k, 3))
        self.prop_kg[idx] = self.rng.uniform(4_200.0, 6_400.0, size=k)
        self.dry_mass[idx] = self.dry_mass_nom * self.rng.uniform(0.99, 1.01, size=k)
        self.thr_scale[idx] = self.rng.uniform(0.975, 1.025, size=k)
        self.drag_scale[idx] = self.rng.uniform(0.88, 1.12, size=k)

        w_mag = self.rng.uniform(0.0, 10.5 * sc, size=k)
        w_az = self.rng.uniform(0.0, 2.0 * pi, size=k)
        self.wind_mean[idx, 0] = w_mag * np.cos(w_az)
        self.wind_mean[idx, 1] = w_mag * np.sin(w_az)
        self.wind_err[idx] = self.rng.normal(0.0, 1.4 * sc, size=(k, 2))
        self.dryden_sigma[idx] = self.rng.uniform(0.5, 3.2 * sc, size=k)
        self.gust[idx] = 0.0
        self.a_dist_est[idx] = 0.0

        hs = self.rng.uniform(0.5, 2.5 * sc + 0.3, size=k)
        tp = np.clip(4.9 + 1.9 * hs + self.rng.normal(0.0, 0.4, size=k), 4.5, 11.2)
        self.wave_omega[idx] = 2.0 * pi / tp
        self.wave_amp_z[idx] = 0.32 * hs
        self.wave_amp_xy[idx] = (0.14 * hs)[:, None] * self.rng.uniform(0.6, 1.2, size=(k, 2))
        # Realistic Marmac RAO deck tilt amplitude (~0.3 to 2.0 deg in SS2-SS4)
        self.wave_amp_rp[idx] = np.radians(0.75 * hs)[:, None] * self.rng.uniform(
            0.5, 1.15, size=(k, 2)
        )
        self.wave_phase[idx] = self.rng.uniform(0.0, 2.0 * pi, size=(k, 3))

        self.gps_blackout[idx] = self.rng.random(k) < 0.15
        self.fdir_fault[idx] = self.rng.random(k) < 0.10
        self.prev_act[idx] = 0.0
        self.prev_u[idx] = np.array([0.0, 0.0, G0], dtype=np.float64)
        self.prev_td[idx] = 0.0
        self.in_vb[idx] = False
        self.prev_dist_pot[idx] = self._potential(idx)

    def _potential(self, idx: NDArray[np.intp] | slice = slice(None)) -> NDArray[np.float64]:
        p_d, v_d, _, _ = self._deck_state(idx)
        p_rel = self.pos[idx] - p_d
        v_rel = self.vel[idx] - v_d
        h = np.maximum(0.0, p_rel[:, 2])
        r_xy = np.hypot(p_rel[:, 0], p_rel[:, 1])
        v_xy = np.hypot(v_rel[:, 0], v_rel[:, 1])
        vz_ref = -np.sqrt(0.80**2 + 2.0 * 4.8 * h)
        return -(0.045 * r_xy + 0.06 * v_xy + 0.035 * np.abs(v_rel[:, 2] - vz_ref))

    def reset(self) -> NDArray[np.float64]:
        self._reset_indices(np.arange(self.n, dtype=np.intp))
        return self._build_obs()

    def _build_obs(self) -> NDArray[np.float64]:
        p_d, v_d, n_d, om_d = self._deck_state()
        p_rel = self.pos - p_d
        v_rel = self.vel - v_d
        mass = self.dry_mass + self.prop_kg
        t_max_1 = self.t_max_1_nom * self.thr_scale
        twr_m = t_max_1 / np.maximum(mass * G0, 1.0) - 1.0
        m_asds = self.asds_mode.astype(np.float64)

        obs = np.zeros((self.n, RL_OBS_DIM), dtype=np.float64)
        obs[:, 0] = np.clip(p_rel[:, 0] / 100.0, -10.0, 10.0)
        obs[:, 1] = np.clip(p_rel[:, 1] / 100.0, -10.0, 10.0)
        obs[:, 2] = np.clip(p_rel[:, 2] / 1_000.0, -0.5, 5.0)
        obs[:, 3] = np.clip(v_rel[:, 0] / 30.0, -10.0, 10.0)
        obs[:, 4] = np.clip(v_rel[:, 1] / 30.0, -10.0, 10.0)
        obs[:, 5] = np.clip(v_rel[:, 2] / 150.0, -5.0, 2.0)
        obs[:, 6] = np.clip(self.tilt[:, 0] / 0.30, -5.0, 5.0)
        obs[:, 7] = np.clip(self.tilt[:, 1] / 0.30, -5.0, 5.0)
        obs[:, 8] = np.clip(self.omega[:, 0] / 0.30, -5.0, 5.0)
        obs[:, 9] = np.clip(self.omega[:, 1] / 0.30, -5.0, 5.0)
        obs[:, 10] = np.clip(self.omega[:, 2] / 0.30, -5.0, 5.0)
        obs[:, 11] = np.clip(self.prop_kg / 8_000.0, 0.0, 4.0)
        obs[:, 12] = np.clip(twr_m, -1.0, 5.0)
        obs[:, 13] = np.clip(self.a_dist_est[:, 0] / 3.0, -5.0, 5.0)
        obs[:, 14] = np.clip(self.a_dist_est[:, 1] / 3.0, -5.0, 5.0)
        obs[:, 15] = np.clip(self.a_dist_est[:, 2] / 3.0, -5.0, 5.0)
        obs[:, 16] = m_asds * np.clip(n_d[:, 0] / 0.10, -5.0, 5.0)
        obs[:, 17] = m_asds * np.clip(n_d[:, 1] / 0.10, -5.0, 5.0)
        obs[:, 18] = m_asds * np.clip(v_d[:, 2] / 1.5, -5.0, 5.0)
        obs[:, 19] = m_asds * np.clip(om_d[:, 0] / 0.08, -5.0, 5.0)
        obs[:, 20] = m_asds * np.clip(om_d[:, 1] / 0.08, -5.0, 5.0)
        obs[:, 21] = m_asds
        obs[:, 22] = self.in_vb.astype(np.float64)
        obs[:, 23] = 0.5 * self.gps_blackout.astype(np.float64) + 0.5 * self.fdir_fault.astype(
            np.float64
        )
        return obs

    def _nominal_guidance(
        self,
        p_rel: NDArray[np.float64],
        v_rel: NDArray[np.float64],
        n_d: NDArray[np.float64],
        mass: NDArray[np.float64],
        a_min: NDArray[np.float64],
        a_max: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Vectorized nominal GFOLD/ZEM-ZEV terminal guidance for hybrid residual training."""
        h = np.maximum(0.0, p_rel[:, 2])
        vz_down = np.maximum(0.0, -v_rel[:, 2])
        v_td = 0.80
        a_lo = 2.6
        a_hi = 7.4
        h_c = np.minimum(h, 520.0)
        v_cap = np.sqrt(v_td * v_td + 2.0 * a_lo * h_c + ((a_hi - a_lo) / 520.0) * h_c * h_c)
        a_ff = a_lo + (a_hi - a_lo) * (h_c / 520.0)
        az_net = np.where(
            vz_down <= 0.85 * v_td,
            -3.5,
            np.clip(a_ff + 1.9 * (vz_down - v_cap), -3.5, a_max - G0),
        )
        u_z = np.where(
            vz_down <= 0.85 * v_td,
            a_min,
            np.clip(az_net + G0 - self.a_dist_est[:, 2], a_min, a_max),
        )

        t_go = np.clip(2.0 * h / np.maximum(vz_down + v_td, 1.5), 1.4, 24.0)
        a_xy_zem = (
            -6.0 * p_rel[:, 0:2] / (t_go[:, None] ** 2)
            - 4.2 * v_rel[:, 0:2] / t_go[:, None]
            - self.a_dist_est[:, 0:2]
        )
        # Smooth transition to terminal velocity-damping near deck (mirrors fsw vertical_body)
        a_xy_vb = -0.85 * p_rel[:, 0:2] - 2.8 * v_rel[:, 0:2] - self.a_dist_est[:, 0:2]
        w_hi = _smoothstep_vec((h - 10.0) / 14.0)[:, None]
        a_xy = w_hi * a_xy_zem + (1.0 - w_hi) * a_xy_vb

        r_xy = np.hypot(p_rel[:, 0], p_rel[:, 1])
        v_xy = np.hypot(v_rel[:, 0], v_rel[:, 1])
        self.in_vb |= ((h <= 28.0) & (r_xy < 3.5) & (v_xy < 3.0)) | (h <= 14.0)

        max_tilt = np.radians(2.2 + 11.3 * _smoothstep_vec((h - 22.0) / 55.0))
        a_lat_lim = u_z * np.tan(max_tilt)
        a_xy_n = np.hypot(a_xy[:, 0], a_xy[:, 1])
        sc = np.where(a_xy_n > a_lat_lim, a_lat_lim / np.maximum(a_xy_n, 1e-9), 1.0)
        a_xy = a_xy * sc[:, None]

        # Gentle deck-normal alignment in VB for ASDS
        vb_f = self.in_vb.astype(np.float64) * self.asds_mode.astype(np.float64)
        a_xy = a_xy + (vb_f * 0.45 * u_z)[:, None] * n_d[:, 0:2]

        u_nom = np.column_stack([a_xy[:, 0], a_xy[:, 1], u_z])
        return u_nom, max_tilt

    def nominal_pure_rl_action(self) -> NDArray[np.float64]:
        """Compute exact normalized [-1, 1]^3 Pure-RL action matching nominal In-Dist guidance."""
        p_d, v_d, n_d, _ = self._deck_state()
        p_rel = self.pos - p_d
        v_rel = self.vel - v_d
        h = np.maximum(0.0, p_rel[:, 2])
        mass = self.dry_mass + np.maximum(0.0, self.prop_kg)
        has_prop = self.prop_kg > 5.0
        a_min = np.where(has_prop, self.t_min_1_nom * self.thr_scale, 0.0) / mass
        a_max = np.where(has_prop, self.t_max_1_nom * self.thr_scale, 0.0) / mass
        u_nom, _ = self._nominal_guidance(p_rel, v_rel, n_d, mass, a_min, a_max)

        max_tilt_rl = np.radians(3.5 + 10.5 * _smoothstep_vec((h - 15.0) / 60.0))
        a_xy_lim = np.maximum(a_max * np.sin(max_tilt_rl), 1e-3)
        a_span = np.maximum(a_max - a_min, 1e-3)
        return np.column_stack(
            [
                np.clip(u_nom[:, 0] / a_xy_lim, -0.98, 0.98),
                np.clip(u_nom[:, 1] / a_xy_lim, -0.98, 0.98),
                np.clip(2.0 * (u_nom[:, 2] - a_min) / a_span - 1.0, -0.98, 0.98),
            ]
        )

    def _vectorized_cbf_project(
        self,
        u_des: NDArray[np.float64],
        u_nom: NDArray[np.float64],
        p_rel: NDArray[np.float64],
        v_rel: NDArray[np.float64],
        n_d: NDArray[np.float64],
        a_min: NDArray[np.float64],
        a_max: NDArray[np.float64],
        max_tilt: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fast vectorized approximation of CbfSafetyFilter3D matching all 5 barriers."""
        h = np.maximum(0.0, p_rel[:, 2])
        cos_th = np.cos(max_tilt)
        tan_th = np.tan(max_tilt)
        a_dec_safe = np.maximum(1.5, 0.88 * (a_max * cos_th - G0))
        v_down_ex = np.maximum(0.0, -v_rel[:, 2] - 0.85)
        h_vert = h - (v_down_ex**2) / (2.0 * a_dec_safe)

        uz_min = a_min * cos_th
        need_v = (v_down_ex > 0.25) & (h_vert < 18.0)
        rhs = (-v_rel[:, 2] - 1.60 * h_vert) * a_dec_safe / np.maximum(v_down_ex, 0.35)
        uz_cbf = G0 - self.a_dist_est[:, 2] + rhs
        uz_min = np.where(need_v, np.minimum(a_max, np.maximum(uz_min, uz_cbf)), uz_min)
        uz_max = np.where(
            (h < 15.0) & (v_rel[:, 2] > 0.15),
            np.maximum(uz_min, np.minimum(a_max, G0 - self.a_dist_est[:, 2] - 1.5 * v_rel[:, 2])),
            a_max,
        )

        # Lateral funnel CBF half-space
        r_safe = np.where(self.asds_mode, 2.0, 1.8) + 0.35 * h
        p_stop = p_rel[:, 0:2] + 2.0 * v_rel[:, 0:2]
        r_stop = np.hypot(p_stop[:, 0], p_stop[:, 1])
        h_lat = r_safe - r_stop
        use_lat = (r_stop > 0.75 * r_safe) & (r_stop > 0.5)
        n_r = p_stop / np.maximum(r_stop[:, None], 1e-6)
        vr_dot = np.sum(n_r * v_rel[:, 0:2], axis=1)
        aa_r = np.sum(n_r * self.a_dist_est[:, 0:2], axis=1)
        b_r = np.maximum(
            (1.25 * h_lat + 0.35 * v_rel[:, 2] - vr_dot) / 2.0 - aa_r,
            -a_max * np.sin(max_tilt),
        )

        u = np.where(np.all(np.isfinite(u_des), axis=1)[:, None], u_des, u_nom).copy()
        if self.cfg.use_cpp_dykstra_cbf:
            from dm100_3d._backend import get_cpp_backend

            cpp = get_cpp_backend()
            if cpp is not None and hasattr(cpp, "cbf_filter_3d_cpp"):
                for i in range(self.n):
                    res_c = cpp.cbf_filter_3d_cpp(
                        (float(u[i, 0]), float(u[i, 1]), float(u[i, 2])),
                        (float(u_nom[i, 0]), float(u_nom[i, 1]), float(u_nom[i, 2])),
                        (float(p_rel[i, 0]), float(p_rel[i, 1])),
                        float(h[i]),
                        (float(v_rel[i, 0]), float(v_rel[i, 1])),
                        float(v_rel[i, 2]),
                        (
                            float(self.a_dist_est[i, 0]),
                            float(self.a_dist_est[i, 1]),
                            float(self.a_dist_est[i, 2]),
                        ),
                        (float(n_d[i, 0]), float(n_d[i, 1]), float(n_d[i, 2])),
                        G0,
                        float(a_min[i]),
                        float(a_max[i]),
                        float(max_tilt[i]),
                        0.65,
                        8.0,
                        self.cfg.dt_sim_s,
                        bool(self.asds_mode[i]),
                        True,
                        (
                            float(self.prev_u[i, 0]),
                            float(self.prev_u[i, 1]),
                            float(self.prev_u[i, 2]),
                        ),
                        (float(self.prev_td[i, 0]), float(self.prev_td[i, 1])),
                    )
                    u[i] = np.asarray(res_c[0], dtype=np.float64)
                    self.prev_td[i] = np.asarray(res_c[10], dtype=np.float64)
                return u, np.linalg.norm(u - u_des, axis=1)
        for _ in range(6):
            u[:, 2] = np.clip(u[:, 2], uz_min, uz_max)
            viol = np.sum(n_r * u[:, 0:2], axis=1) - b_r
            push = np.where(use_lat & (viol > 0.0), viol, 0.0)
            u[:, 0:2] -= push[:, None] * n_r
            nrm = np.linalg.norm(u, axis=1)
            sc_b = np.where(nrm > a_max, a_max / np.maximum(nrm, 1e-9), 1.0)
            u *= sc_b[:, None]
            # Tilt cone around deck normal
            z_c = np.sum(u * n_d, axis=1)
            perp = u - z_c[:, None] * n_d
            r_c = np.linalg.norm(perp, axis=1)
            need_c = (r_c > tan_th * z_c) & (z_c > 0.0)
            sc_c = np.where(need_c, (tan_th * z_c) / np.maximum(r_c, 1e-9), 1.0)
            u = z_c[:, None] * n_d + perp * sc_c[:, None]

        corr = np.linalg.norm(u - u_des, axis=1)
        return u, corr

    def step(
        self, action: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], dict[str, float]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        dt = self.cfg.dt_sim_s
        n_rep = self.cfg.action_repeat

        rew = np.zeros(self.n, dtype=np.float64)
        done = np.zeros(self.n, dtype=bool)
        landed_ok = np.zeros(self.n, dtype=bool)
        crashed = np.zeros(self.n, dtype=bool)
        cbf_corr_sum = np.zeros(self.n, dtype=np.float64)

        for _ in range(n_rep):
            active = ~done
            if not np.any(active):
                break
            p_d, v_d, n_d, om_d = self._deck_state()
            p_rel = self.pos - p_d
            v_rel = self.vel - v_d
            h = np.maximum(0.0, p_rel[:, 2])
            r_xy_s = np.hypot(p_rel[:, 0], p_rel[:, 1])
            v_xy_s = np.hypot(v_rel[:, 0], v_rel[:, 1])
            self.in_vb |= ((h <= 28.0) & (r_xy_s < 3.5) & (v_xy_s < 3.0)) | (h <= 14.0)

            mass = self.dry_mass + np.maximum(0.0, self.prop_kg)
            has_prop = self.prop_kg > 5.0
            t_min = np.where(has_prop, self.t_min_1_nom * self.thr_scale, 0.0)
            t_max = np.where(has_prop, self.t_max_1_nom * self.thr_scale, 0.0)
            a_min = t_min / mass
            a_max = t_max / mass

            if self.cfg.mode == "pure_rl":
                max_tilt = np.radians(3.5 + 10.5 * _smoothstep_vec((h - 15.0) / 60.0))
                a_xy_lim = a_max * np.sin(max_tilt)
                u_cmd = np.column_stack(
                    [
                        act[:, 0] * a_xy_lim,
                        act[:, 1] * a_xy_lim,
                        a_min + 0.5 * (act[:, 2] + 1.0) * (a_max - a_min),
                    ]
                )
            else:
                u_nom, max_tilt = self._nominal_guidance(p_rel, v_rel, n_d, mass, a_min, a_max)
                w_rl = _smoothstep_vec((h - 2.0) / 8.0)
                u_des = u_nom + np.column_stack(
                    [
                        w_rl * self.cfg.residual_xy_max_m_s2 * act[:, 0],
                        w_rl * self.cfg.residual_xy_max_m_s2 * act[:, 1],
                        w_rl * self.cfg.residual_z_max_m_s2 * act[:, 2],
                    ]
                )
                u_cmd, corr = self._vectorized_cbf_project(
                    u_des, u_nom, p_rel, v_rel, n_d, a_min, a_max, max_tilt
                )
                cbf_corr_sum += corr

            # 2nd-order CSI attitude tracking lag (omega_n = 1.65 rad/s, zeta = 0.85)
            th_cmd = np.column_stack(
                [
                    np.arctan2(u_cmd[:, 0], np.maximum(u_cmd[:, 2], 1.0)),
                    np.arctan2(u_cmd[:, 1], np.maximum(u_cmd[:, 2], 1.0)),
                ]
            )
            th_acc = (1.65**2) * (th_cmd - self.tilt) - (2.0 * 0.85 * 1.65) * self.omega[:, 0:2]
            th_acc = np.clip(th_acc, -np.radians(12.0), np.radians(12.0))
            self.omega[:, 0:2] = np.clip(
                self.omega[:, 0:2] + th_acc * dt, -np.radians(20.0), np.radians(20.0)
            )
            self.tilt += self.omega[:, 0:2] * dt

            # Actual thrust vector from lagged body tilt + thrust magnitude
            t_mag = np.clip(np.linalg.norm(u_cmd, axis=1) * mass, t_min, t_max)
            c_tx = np.cos(self.tilt[:, 0])
            c_ty = np.cos(self.tilt[:, 1])
            a_thr = (t_mag / mass)[:, None] * np.column_stack(
                [np.sin(self.tilt[:, 0]), np.sin(self.tilt[:, 1]), c_tx * c_ty]
            )

            # Continuous Dryden OU turbulence + exponential atmosphere aero drag + ground effect
            rho = 1.225 * np.exp(-h / 8_500.0)
            tau_g = 1.8
            self.gust = self.gust * np.exp(-dt / tau_g) + self.dryden_sigma[:, None] * np.sqrt(
                1.0 - np.exp(-2.0 * dt / tau_g)
            ) * self.rng.normal(0.0, 1.0, size=(self.n, 3)) * np.array([1.0, 1.0, 0.35])
            w_true = np.column_stack(
                [
                    self.wind_mean[:, 0] + self.wind_err[:, 0] + self.gust[:, 0],
                    self.wind_mean[:, 1] + self.wind_err[:, 1] + self.gust[:, 1],
                    self.gust[:, 2],
                ]
            )
            v_air = self.vel - w_true
            v_air_n = np.linalg.norm(v_air, axis=1)
            q_pa = 0.5 * rho * v_air_n * v_air_n
            a_aero = (
                -1.65
                * self.drag_scale[:, None]
                * (q_pa * self.area_ref / mass)[:, None]
                * (v_air / np.maximum(v_air_n[:, None], 1.0))
            )
            # Ground-effect cushion lift below 12 m
            ge_w = 1.0 - _smoothstep_vec((h - 10.0) / 5.0)
            a_ge_z = ge_w * 0.06 * (t_mag / mass) * np.exp(-h / 3.75)

            # Causal estimator tracking of disturbance acceleration (0.45 s lag)
            a_dist_true = a_aero + np.column_stack([np.zeros(self.n), np.zeros(self.n), a_ge_z])
            self.a_dist_est += (1.0 - np.exp(-dt / 0.45)) * (a_dist_true - self.a_dist_est)

            # Integrate 3D translational kinematics + propellant burn
            acc_w = a_thr + a_dist_true + np.array([0.0, 0.0, -G0])
            self.vel[active] += acc_w[active] * dt
            self.pos[active] += self.vel[active] * dt
            mdot = t_mag / (self.isp_s * G0)
            self.prop_kg[active] = np.maximum(0.0, self.prop_kg[active] - mdot[active] * dt)
            self.t_s[active] += dt
            rew[active] -= 0.0018 * mdot[active] * dt

            # Check touchdown or timeout
            p_d2, v_d2, n_d2, om_d2 = self._deck_state()
            p_rel2 = self.pos - p_d2
            v_rel2 = self.vel - v_d2
            hit = active & (p_rel2[:, 2] <= 0.0)
            timeout = active & (self.t_s >= self.cfg.max_episode_s) & (~hit)

            if np.any(hit):
                r_err = np.hypot(p_rel2[hit, 0], p_rel2[hit, 1])
                v_h = np.hypot(v_rel2[hit, 0], v_rel2[hit, 1])
                v_z = np.abs(v_rel2[hit, 2])
                # Deck-relative tilt [deg]
                b_vec = np.column_stack(
                    [
                        np.sin(self.tilt[hit, 0]),
                        np.sin(self.tilt[hit, 1]),
                        np.cos(self.tilt[hit, 0]) * np.cos(self.tilt[hit, 1]),
                    ]
                )
                dot_bn = np.clip(np.sum(b_vec * n_d2[hit], axis=1), -1.0, 1.0)
                rel_tilt_deg = np.degrees(np.arccos(dot_bn))
                rel_rate_deg = np.degrees(
                    np.hypot(
                        self.omega[hit, 0] - om_d2[hit, 0],
                        self.omega[hit, 1] - om_d2[hit, 1],
                    )
                )

                ok_h = (
                    (r_err <= 2.0)
                    & (v_z <= 1.6)
                    & (v_h <= 0.80)
                    & (rel_tilt_deg <= 3.5)
                    & (rel_rate_deg <= 2.5)
                )
                hard_h = (r_err > 15.0) | (v_z > 4.0) | (rel_tilt_deg > 12.0)

                term_r = (
                    40.0 * ok_h.astype(np.float64)
                    + 18.0 * np.exp(-r_err / 0.50)
                    + 12.0 * np.exp(-np.maximum(0.0, v_z - 0.70) / 0.55)
                    + 10.0 * np.exp(-v_h / 0.35)
                    + 8.0 * np.exp(-rel_tilt_deg / 1.2)
                    - 40.0 * hard_h.astype(np.float64)
                    - 1.2 * np.minimum(r_err, 40.0)
                    - 3.5 * np.maximum(0.0, v_z - 1.5)
                    - 2.0 * np.maximum(0.0, v_h - 0.5)
                )
                rew[hit] += term_r
                landed_ok[hit] = ok_h
                crashed[hit] = hard_h
                done[hit] = True

            if np.any(timeout):
                rew[timeout] -= 35.0
                crashed[timeout] = True
                done[timeout] = True

        # Potential-based dense shaping + smoothness penalty
        new_pot = self._potential()
        rew += np.where(done, 0.0, new_pot - self.prev_dist_pot)
        rew -= 0.03 * np.sum((act - self.prev_act) ** 2, axis=1)
        rew -= 0.12 * np.sum(self.omega[:, 0:2] ** 2, axis=1)
        if self.cfg.mode == "hybrid_cbf":
            rew -= 0.04 * np.sum(act**2, axis=1)
        self.prev_act = act.copy()
        self.prev_dist_pot = new_pot

        info = {
            "n_done": float(np.sum(done)),
            "n_pass": float(np.sum(landed_ok)),
            "n_crash": float(np.sum(crashed)),
            "mean_cbf_corr": float(np.mean(cbf_corr_sum / max(n_rep, 1))),
        }

        if np.any(done):
            self._reset_indices(np.flatnonzero(done))
        return self._build_obs(), rew, done, info
