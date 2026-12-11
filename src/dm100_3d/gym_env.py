"""DM100-R v7.0 Open-Source Standard Gymnasium Environments (`dm100_3d.gym_env`).

L20.1 Zero Sim-to-Sim Safe-RL & GNC Benchmark Suite (`dm100-bench`):
  1. `DM100LandingEnv`:
     Fast 20 Hz powered-descent terminal landing environment across `rtls`, `asds`,
     `chopstick_catch`, and `mars_srp`, upgraded to DM100-R propulsion/mass and **100%
     bit-aligned** with C++20 `dm100::fsw::build_terminal_rl_obs()` (24D float64 vector)
     so policies trained here deploy directly inside C++20 `MlpPolicyCpp` with zero gap.
     Includes seeded `observation_noise`, pure C++20 5-barrier Dykstra CBF-QP shield,
     `render()` (`human`/`ansi`/`rgb_array`), and `gymnasium.register()` hooks.
  2. `DM100Full6DOFEnv`:
     Real MuJoCo 6DOF rigid+flex+slosh+ASDS terminal landing environment wrapping
     `MuJoCoPlant3D` + `RtlsController3D` with exact 24D `build_terminal_rl_obs()`
     observations and C++20 Dykstra CBF-QP safety projection.

Zero mandatory runtime dependency on `gymnasium`: automatically subclasses `gymnasium.Env`
and uses `gymnasium.spaces.Box` when installed, or provides a drop-in API-compatible shim.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, radians, sin, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dm100_3d._backend import get_cpp_backend
from dm100_3d.physics.v40_nextgen import (
    mars_atmosphere_at,
    mars_gravity_at,
    mars_srp_drag_multiplier,
)
from dm100_3d.rl.mlp_policy import RL_ACT_DIM, RL_OBS_DIM, build_terminal_rl_obs

try:  # pragma: no cover - optional dependency
    import gymnasium as gym
    from gymnasium.spaces import Box as _GymBox

    _EnvBase: type[Any] = gym.Env
    _HAS_GYMNASIUM = True
except ImportError:

    class _FallbackBox:
        """Zero-dependency Gymnasium Box-compatible continuous space."""

        def __init__(
            self,
            low: float | NDArray[np.float64],
            high: float | NDArray[np.float64],
            shape: tuple[int, ...],
            dtype: Any = np.float64,
        ) -> None:
            self.shape = tuple(shape)
            self.dtype = np.dtype(dtype)
            self.low = np.broadcast_to(np.asarray(low, dtype=self.dtype), self.shape).copy()
            self.high = np.broadcast_to(np.asarray(high, dtype=self.dtype), self.shape).copy()

        def contains(self, x: Any) -> bool:
            arr = np.asarray(x, dtype=self.dtype)
            return bool(
                arr.shape == self.shape and np.all(arr >= self.low) and np.all(arr <= self.high)
            )

        def sample(self, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
            g = rng or np.random.default_rng()
            lo = np.where(np.isfinite(self.low), self.low, -1.0)
            hi = np.where(np.isfinite(self.high), self.high, 1.0)
            return g.uniform(lo, hi).astype(self.dtype)

    class _FallbackEnv:
        metadata: dict[str, Any] = {}

    _GymBox = _FallbackBox  # type: ignore[assignment]
    _EnvBase = _FallbackEnv
    _HAS_GYMNASIUM = False


SUPPORTED_GYM_MODES = ("rtls", "asds", "chopstick_catch", "mars_srp")


@dataclass(frozen=True, slots=True)
class GymEnvConfig:
    mode: str = "rtls"
    dt_s: float = 0.05  # 20 Hz RL control step
    max_steps: int = 800
    cbf_shield: bool = True
    residual_scale_xy_m_s2: float = 1.8
    residual_scale_z_m_s2: float = 1.2
    observation_noise: float = 0.0  # 0.0 = exact noiseless; >0 = scaled causal sensor noise
    render_mode: str | None = None
    vehicle_class: str = "dm100_r"  # "dm100_r" (8.4t dry / 262.9 kN) | "block2" (6.55t / 221.4 kN)


class DM100LandingEnv(_EnvBase):
    """Standard Gymnasium-compatible 6DOF Powered-Descent Environment (`dm100-bench`).

    Observation space (24D causal float64 vector, bit-aligned with C++20 `mlp_policy.hpp`):
      [0..1]   relative horizontal pos (x, y) / 100 m
      [2]      vertical clearance h_vref / 1000 m
      [3..4]   relative horizontal vel (vx, vy) / 30 m/s
      [5]      relative vertical vel vz_rel / 150 m/s
      [6..7]   body tilt (tx, ty) / 0.30 rad
      [8..10]  body angular rate (wx, wy, wz) / 0.30 rad/s
      [11]     main propellant remaining / 8000 kg
      [12]     single-engine TWR margin (T_max / (m*g) - 1)
      [13..15] estimated disturbance accel a_dist_est / 3.0 m/s^2
      [16..17] ASDS deck normal (nx, ny) / 0.10 (0 if RTLS)
      [18]     ASDS deck heave vel vz_d / 1.5 m/s (0 if RTLS)
      [19..20] ASDS deck angular rate (om_x, om_y) / 0.08 rad/s (0 if RTLS)
      [21]     asds_mode_active flag (1.0 or 0.0)
      [22]     vertical_body terminal alignment flag (1.0 or 0.0)
      [23]     0.5*gps_blackout + 0.5*fdir_fault_active
    """

    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config: GymEnvConfig | None = None,
        *,
        mode: str | None = None,
        cbf_shield: bool | None = None,
        max_steps: int | None = None,
        observation_noise: float | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        cfg = config or GymEnvConfig()
        cfg = GymEnvConfig(
            mode=mode if mode is not None else cfg.mode,
            dt_s=cfg.dt_s,
            max_steps=max_steps if max_steps is not None else cfg.max_steps,
            cbf_shield=cbf_shield if cbf_shield is not None else cfg.cbf_shield,
            residual_scale_xy_m_s2=cfg.residual_scale_xy_m_s2,
            residual_scale_z_m_s2=cfg.residual_scale_z_m_s2,
            observation_noise=(
                observation_noise if observation_noise is not None else cfg.observation_noise
            ),
            render_mode=render_mode if render_mode is not None else cfg.render_mode,
            vehicle_class=cfg.vehicle_class,
        )
        if cfg.mode not in SUPPORTED_GYM_MODES:
            raise ValueError(
                f"Unsupported mode {cfg.mode!r}; expected one of {SUPPORTED_GYM_MODES}"
            )
        self.config = cfg
        self.render_mode = cfg.render_mode
        self.observation_space = _GymBox(
            low=-10.0, high=10.0, shape=(RL_OBS_DIM,), dtype=np.float64
        )
        self.action_space = _GymBox(low=-1.0, high=1.0, shape=(RL_ACT_DIM,), dtype=np.float64)

        self._rng = np.random.default_rng(4000)
        self._t = 0.0
        self._step_idx = 0
        self._pos = np.zeros(3, dtype=np.float64)
        self._vel = np.zeros(3, dtype=np.float64)
        self._tilt_xy = np.zeros(2, dtype=np.float64)
        self._omega = np.zeros(3, dtype=np.float64)
        self._prop_kg = 5_000.0
        self._init_prop_kg = 5_000.0
        self._dry_mass_kg = 8_400.0 if cfg.vehicle_class == "dm100_r" else 6_550.0
        self._t_max_n = (1_840_000.0 / 7.0) if cfg.vehicle_class == "dm100_r" else 221_428.6
        self._t_min_n = self._t_max_n * 0.36
        self._isp_s = 344.0 if cfg.vehicle_class == "dm100_r" else 325.0
        self._wind_xy = np.zeros(2, dtype=np.float64)
        self._a_dist_est = np.zeros(3, dtype=np.float64)
        self._wave_phase = 0.0
        self._wave_amp_m = 0.0
        self._wave_tilt_rad = np.zeros(2, dtype=np.float64)
        self._prev_u = np.array([0.0, 0.0, 12.0], dtype=np.float64)
        self._prev_theta_dot = np.zeros(2, dtype=np.float64)
        self._cbf_interventions = 0
        self._target_z_m = 0.0
        self._vertical_body = False
        self._gps_blackout = False
        self._fdir_fault = False
        self._traj_xy: list[tuple[float, float, float]] = []

    def _gravity(self, z_m: float) -> float:
        return mars_gravity_at(z_m) if self.config.mode == "mars_srp" else 9.80665

    def _deck_kinematics(
        self, t: float
    ) -> tuple[float, float, tuple[float, float, float], tuple[float, float, float]]:
        if self.config.mode != "asds":
            return self._target_z_m, 0.0, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
        w = 0.72
        z_d = 4.0 + self._wave_amp_m * sin(w * t + self._wave_phase)
        vz_d = self._wave_amp_m * w * cos(w * t + self._wave_phase)
        roll = float(self._wave_tilt_rad[0]) * sin(0.87 * w * t + self._wave_phase + 0.5)
        pitch = float(self._wave_tilt_rad[1]) * sin(1.13 * w * t + self._wave_phase + 1.1)
        nx = sin(pitch)
        ny = -sin(roll)
        nz = sqrt(max(0.25, 1.0 - nx * nx - ny * ny))
        om_x = float(self._wave_tilt_rad[0]) * 0.87 * w * cos(0.87 * w * t + self._wave_phase + 0.5)
        om_y = float(self._wave_tilt_rad[1]) * 1.13 * w * cos(1.13 * w * t + self._wave_phase + 1.1)
        return z_d, vz_d, (nx, ny, nz), (om_x, om_y, 0.0)

    def _nominal_accel(self) -> NDArray[np.float64]:
        z_tgt, vz_tgt, _, _ = self._deck_kinematics(self._t)
        h = max(0.0, float(self._pos[2]) - z_tgt)
        vz_rel = float(self._vel[2]) - vz_tgt
        g_loc = self._gravity(h)
        v_td = 0.65
        a_v = 1.8 if self.config.mode == "mars_srp" else 3.4
        v_ref = sqrt(v_td * v_td + 2.0 * a_v * h)
        az = max(0.5 * g_loc, a_v + 2.0 * (-vz_rel - v_ref) + g_loc)
        t_go = max(1.6, 2.0 * h / max(-vz_rel + v_td, 1.4))
        if h > 4.0:
            ax = -7.0 * float(self._pos[0]) / (t_go * t_go) - 5.4 * float(self._vel[0]) / t_go
            ay = -7.0 * float(self._pos[1]) / (t_go * t_go) - 5.4 * float(self._vel[1]) / t_go
        else:
            ax = -0.6 * float(self._pos[0]) - 2.4 * float(self._vel[0])
            ay = -0.6 * float(self._pos[1]) - 2.4 * float(self._vel[1])
        return np.array([ax, ay, az], dtype=np.float64)

    def _build_obs(self) -> NDArray[np.float64]:
        z_tgt, vz_tgt, n_d, om_d = self._deck_kinematics(self._t)
        h = max(0.0, float(self._pos[2]) - z_tgt)
        g_loc = self._gravity(h)
        mass = self._dry_mass_kg + max(0.0, self._prop_kg)
        twr_margin = (self._t_max_n / max(mass * g_loc, 1.0)) - 1.0

        px = float(self._pos[0])
        py = float(self._pos[1])
        vx = float(self._vel[0])
        vy = float(self._vel[1])
        vz_r = float(self._vel[2]) - vz_tgt
        tx = float(self._tilt_xy[0])
        ty = float(self._tilt_xy[1])
        om = (float(self._omega[0]), float(self._omega[1]), float(self._omega[2]))

        sig = max(0.0, float(self.config.observation_noise))
        if sig > 0.0:
            px += float(self._rng.normal(0.0, 0.08 * sig))
            py += float(self._rng.normal(0.0, 0.08 * sig))
            h = max(0.0, h + float(self._rng.normal(0.0, 0.06 * sig)))
            vx += float(self._rng.normal(0.0, 0.04 * sig))
            vy += float(self._rng.normal(0.0, 0.04 * sig))
            vz_r += float(self._rng.normal(0.0, 0.04 * sig))
            tx += float(self._rng.normal(0.0, 0.002 * sig))
            ty += float(self._rng.normal(0.0, 0.002 * sig))
            om = (
                om[0] + float(self._rng.normal(0.0, 0.003 * sig)),
                om[1] + float(self._rng.normal(0.0, 0.003 * sig)),
                om[2] + float(self._rng.normal(0.0, 0.003 * sig)),
            )

        return build_terminal_rl_obs(
            p_rel_xy=(px, py),
            h_vref=h,
            v_rel_xy=(vx, vy),
            vz_rel=vz_r,
            tilt_x_rad=tx,
            tilt_y_rad=ty,
            omega_body_rad_s=om,
            main_propellant_kg=max(0.0, self._prop_kg),
            twr_margin=twr_margin,
            a_dist_est_enu=(
                float(self._a_dist_est[0]),
                float(self._a_dist_est[1]),
                float(self._a_dist_est[2]),
            ),
            deck_normal_enu=n_d,
            deck_vz_m_s=vz_tgt,
            deck_omega_world_rad_s=om_d,
            asds_mode_active=(self.config.mode == "asds"),
            vertical_body=self._vertical_body,
            gps_blackout=self._gps_blackout,
            fdir_fault_active=self._fdir_fault,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._t = 0.0
        self._step_idx = 0
        self._cbf_interventions = 0
        self._tilt_xy = np.zeros(2, dtype=np.float64)
        self._omega = np.zeros(3, dtype=np.float64)
        self._prev_theta_dot = np.zeros(2, dtype=np.float64)
        self._a_dist_est = np.zeros(3, dtype=np.float64)
        self._vertical_body = False
        self._gps_blackout = False
        self._fdir_fault = False

        m = self.config.mode
        is_dm100r = self.config.vehicle_class == "dm100_r"
        if m == "mars_srp":
            self._dry_mass_kg = 8_550.0
            self._init_prop_kg = 8_500.0
            self._t_max_n = 220_000.0
            self._t_min_n = 20_000.0
            self._isp_s = 352.0
            self._target_z_m = 0.0
            self._pos = np.array(
                [
                    self._rng.uniform(-160.0, -90.0),
                    self._rng.uniform(-40.0, 40.0),
                    self._rng.uniform(460.0, 560.0),
                ],
                dtype=np.float64,
            )
            self._vel = np.array(
                [self._rng.uniform(14.0, 22.0), self._rng.uniform(-4.0, 4.0), -42.0],
                dtype=np.float64,
            )
            self._wind_xy = self._rng.uniform(-8.0, 8.0, size=2)
            self._wave_amp_m = 0.0
            self._wave_tilt_rad = np.zeros(2, dtype=np.float64)
        elif m == "chopstick_catch":
            self._dry_mass_kg = 7_450.0 if is_dm100r else 5_720.0
            self._init_prop_kg = 4_800.0 if is_dm100r else 4_200.0
            self._t_max_n = (1_840_000.0 / 7.0) if is_dm100r else 221_428.6
            self._t_min_n = self._t_max_n * 0.36
            self._isp_s = 344.0 if is_dm100r else 325.0
            self._target_z_m = 32.0
            self._pos = np.array(
                [
                    self._rng.uniform(-45.0, 45.0),
                    self._rng.uniform(-45.0, 45.0),
                    self._rng.uniform(420.0, 520.0),
                ],
                dtype=np.float64,
            )
            self._vel = np.array(
                [self._rng.uniform(-8.0, 8.0), self._rng.uniform(-8.0, 8.0), -58.0],
                dtype=np.float64,
            )
            self._wind_xy = self._rng.uniform(-8.0, 8.0, size=2)
            self._wave_amp_m = 0.0
            self._wave_tilt_rad = np.zeros(2, dtype=np.float64)
        elif m == "asds":
            self._dry_mass_kg = 8_400.0 if is_dm100r else 6_550.0
            self._init_prop_kg = 5_200.0 if is_dm100r else 4_200.0
            self._t_max_n = (1_840_000.0 / 7.0) if is_dm100r else 221_428.6
            self._t_min_n = self._t_max_n * 0.36
            self._isp_s = 344.0 if is_dm100r else 325.0
            self._target_z_m = 4.0
            self._wave_amp_m = float(self._rng.uniform(0.6, 1.4))
            self._wave_phase = float(self._rng.uniform(0.0, 6.283))
            self._wave_tilt_rad = np.radians(self._rng.uniform(0.5, 2.0, size=2))
            self._pos = np.array(
                [
                    self._rng.uniform(-55.0, 55.0),
                    self._rng.uniform(-55.0, 55.0),
                    self._rng.uniform(420.0, 520.0),
                ],
                dtype=np.float64,
            )
            self._vel = np.array(
                [self._rng.uniform(-9.0, 9.0), self._rng.uniform(-9.0, 9.0), -60.0],
                dtype=np.float64,
            )
            self._wind_xy = self._rng.uniform(-10.0, 10.0, size=2)
        else:  # rtls
            self._dry_mass_kg = 8_400.0 if is_dm100r else 6_550.0
            self._init_prop_kg = 5_200.0 if is_dm100r else 4_200.0
            self._t_max_n = (1_840_000.0 / 7.0) if is_dm100r else 221_428.6
            self._t_min_n = self._t_max_n * 0.36
            self._isp_s = 344.0 if is_dm100r else 325.0
            self._target_z_m = 0.0
            self._pos = np.array(
                [
                    self._rng.uniform(-50.0, 50.0),
                    self._rng.uniform(-50.0, 50.0),
                    self._rng.uniform(420.0, 520.0),
                ],
                dtype=np.float64,
            )
            self._vel = np.array(
                [self._rng.uniform(-8.0, 8.0), self._rng.uniform(-8.0, 8.0), -58.0],
                dtype=np.float64,
            )
            self._wind_xy = self._rng.uniform(-9.0, 9.0, size=2)
            self._wave_amp_m = 0.0
            self._wave_tilt_rad = np.zeros(2, dtype=np.float64)

        self._prop_kg = self._init_prop_kg
        self._prev_u = self._nominal_accel()
        self._traj_xy = [(float(self._pos[0]), float(self._pos[1]), float(self._pos[2]))]
        return self._build_obs(), {
            "mode": self.config.mode,
            "has_gymnasium": _HAS_GYMNASIUM,
            "obs_schema": "dm100_fsw_mlp_v70_24d",
        }

    def step(self, action: Any) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1.0, 1.0)
        z_tgt, vz_tgt, n_d, _ = self._deck_kinematics(self._t)
        h = max(0.0, float(self._pos[2]) - z_tgt)
        g_loc = self._gravity(h)
        mass = self._dry_mass_kg + max(0.0, self._prop_kg)
        isp = self._isp_s
        t_min = self._t_min_n
        t_max = self._t_max_n

        r_xy_pre = hypot(float(self._pos[0]), float(self._pos[1]))
        v_xy_pre = hypot(float(self._vel[0]), float(self._vel[1]))
        self._vertical_body = self._vertical_body or (
            (h <= 28.0 and r_xy_pre < 3.5 and v_xy_pre < 3.0) or h <= 14.0
        )

        u_nom = self._nominal_accel()
        u_cmd = u_nom + np.array(
            [
                act[0] * self.config.residual_scale_xy_m_s2,
                act[1] * self.config.residual_scale_xy_m_s2,
                act[2] * self.config.residual_scale_z_m_s2,
            ],
            dtype=np.float64,
        )

        cbf_intervened = False
        if self.config.cbf_shield:
            cpp = get_cpp_backend()
            if cpp is not None and hasattr(cpp, "cbf_filter_3d_cpp"):
                res_cbf = cpp.cbf_filter_3d_cpp(
                    (float(u_cmd[0]), float(u_cmd[1]), float(u_cmd[2])),
                    (float(u_nom[0]), float(u_nom[1]), float(u_nom[2])),
                    (float(self._pos[0]), float(self._pos[1])),
                    h,
                    (float(self._vel[0]), float(self._vel[1])),
                    float(self._vel[2]) - vz_tgt,
                    (
                        float(self._a_dist_est[0]),
                        float(self._a_dist_est[1]),
                        float(self._a_dist_est[2]),
                    ),
                    n_d,
                    g_loc,
                    t_min / mass,
                    t_max / mass,
                    radians(18.0 if h > 10.0 else 3.0),
                    0.65,
                    2.0 if self.config.mode == "chopstick_catch" else 8.0,
                    self.config.dt_s,
                    self.config.mode == "asds",
                    True,
                    (float(self._prev_u[0]), float(self._prev_u[1]), float(self._prev_u[2])),
                    (float(self._prev_theta_dot[0]), float(self._prev_theta_dot[1])),
                )
                u_cmd = np.asarray(res_cbf[0], dtype=np.float64)
                cbf_intervened = bool(res_cbf[1])
                self._prev_theta_dot = np.asarray(res_cbf[10], dtype=np.float64)
                if cbf_intervened:
                    self._cbf_interventions += 1

        u_mag = float(np.linalg.norm(u_cmd))
        thr_n = float(np.clip(u_mag * mass, t_min, t_max)) if self._prop_kg > 0.0 else 0.0
        u_dir = (u_cmd / max(u_mag, 1e-6)) if u_mag > 1e-6 else np.array([0.0, 0.0, 1.0])
        a_thr = u_dir * (thr_n / mass)
        self._prev_u = a_thr.copy()

        tgt_tilt = np.array([u_dir[0], u_dir[1]], dtype=np.float64)
        self._omega[:2] = (tgt_tilt - self._tilt_xy) / max(self.config.dt_s * 3.0, 0.1)
        self._tilt_xy = self._tilt_xy + self._omega[:2] * self.config.dt_s

        v_air = np.array(
            [self._vel[0] - self._wind_xy[0], self._vel[1] - self._wind_xy[1], self._vel[2]],
            dtype=np.float64,
        )
        spd = float(np.linalg.norm(v_air))
        if self.config.mode == "mars_srp":
            rho, _, _, a_ms = mars_atmosphere_at(h)
            q_pa = 0.5 * rho * spd * spd
            c_t = (thr_n / (q_pa * 7.55)) if q_pa > 1.0 else 0.0
            drag_mult = mars_srp_drag_multiplier(spd / max(a_ms, 1.0), c_t)
        else:
            rho = 1.225 * np.exp(-h / 8_500.0)
            q_pa = 0.5 * rho * spd * spd
            drag_mult = 0.7
        a_drag = (
            (-q_pa * 7.55 * 0.9 * drag_mult / max(mass * spd, 1.0)) * v_air
            if spd > 1e-4
            else np.zeros(3, dtype=np.float64)
        )
        # Causal low-pass disturbance observer (matches MEKF accel-bias channel)
        self._a_dist_est = 0.80 * self._a_dist_est + 0.20 * a_drag
        a_tot = a_thr + a_drag + np.array([0.0, 0.0, -g_loc], dtype=np.float64)

        dt = self.config.dt_s
        self._pos = self._pos + self._vel * dt + 0.5 * a_tot * dt * dt
        self._vel = self._vel + a_tot * dt
        self._prop_kg = max(0.0, self._prop_kg - (thr_n / (isp * 9.80665)) * dt)
        self._t += dt
        self._step_idx += 1
        self._traj_xy.append((float(self._pos[0]), float(self._pos[1]), float(self._pos[2])))

        z_tgt_n, vz_tgt_n, _, _ = self._deck_kinematics(self._t)
        h_next = float(self._pos[2]) - z_tgt_n
        r_xy = hypot(float(self._pos[0]), float(self._pos[1]))
        v_xy = hypot(float(self._vel[0]), float(self._vel[1]))
        vz_rel = abs(float(self._vel[2]) - vz_tgt_n)

        terminated = h_next <= 0.0 or self._prop_kg <= 0.0
        truncated = (not terminated) and (self._step_idx >= self.config.max_steps)

        reward = -0.01 * (thr_n / t_max) - 0.002 * r_xy - (0.05 if cbf_intervened else 0.0)
        landed_ok = False
        outcome = "running"
        if terminated:
            pos_lim = 1.2 if self.config.mode == "chopstick_catch" else 2.5
            landed_ok = (h_next <= 0.0) and (r_xy <= pos_lim) and (vz_rel <= 1.8) and (v_xy <= 0.7)
            outcome = (
                "landed"
                if landed_ok
                else ("fuel_exhausted" if self._prop_kg <= 0.0 else "hard_landing")
            )
            reward += 100.0 if landed_ok else -(10.0 + 2.0 * vz_rel + 0.5 * r_xy)
        elif truncated:
            outcome = "timeout"

        info = {
            "mode": self.config.mode,
            "outcome": outcome,
            "altitude_clear_m": h_next,
            "pos_err_m": r_xy,
            "vz_rel_m_s": vz_rel,
            "v_xy_m_s": v_xy,
            "propellant_remaining_kg": self._prop_kg,
            "cbf_intervened": cbf_intervened,
            "cbf_interventions": self._cbf_interventions,
            "landed_ok": landed_ok,
        }
        return self._build_obs(), float(reward), terminated, truncated, info

    def render(self, mode: str | None = None) -> str | NDArray[np.uint8] | None:
        """Render current landing state (`human`/`ansi` HUD string or `rgb_array` 240x320x3)."""
        rm = mode or self.render_mode or "ansi"
        z_tgt, vz_tgt, _, _ = self._deck_kinematics(self._t)
        h = max(0.0, float(self._pos[2]) - z_tgt)
        r_xy = hypot(float(self._pos[0]), float(self._pos[1]))
        hud = (
            f"[DM100-R {self.config.mode.upper()}] t={self._t:5.2f}s "
            f"h={h:6.1f}m r_xy={r_xy:5.2f}m vz={self._vel[2] - vz_tgt:6.2f}m/s "
            f"prop={self._prop_kg:6.1f}kg cbf={self._cbf_interventions}"
        )
        if rm == "human":
            print(hud)
            return hud
        if rm == "ansi":
            return hud
        if rm == "rgb_array":
            # Oxford Navy (#002147) minimalist side-view trajectory canvas (zero matplotlib dep)
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            img[:, :] = (242, 245, 250)  # light editorial canvas
            img[215:, :] = (0, 33, 71)  # Oxford Navy ground / barge horizon
            img[211:215, 145:175] = (180, 130, 30)  # pad / ASDS landing target marker
            for px, _, pz in self._traj_xy[-200:]:
                u = int(np.clip(160.0 + px * 1.2, 2, 317))
                v = int(np.clip(212.0 - (pz - z_tgt) * 0.36, 4, 212))
                img[v - 1 : v + 2, u - 1 : u + 2] = (0, 33, 71)
            # Current booster marker
            u0 = int(np.clip(160.0 + float(self._pos[0]) * 1.2, 3, 316))
            v0 = int(np.clip(212.0 - h * 0.36, 5, 211))
            img[v0 - 3 : v0 + 3, u0 - 2 : u0 + 3] = (185, 28, 28)
            return img
        return None


class DM100Full6DOFEnv(_EnvBase):
    """Real MuJoCo 6DOF Terminal Powered-Descent Gymnasium Environment (L20.1).

    Wraps the full `MuJoCoPlant3D` rigid+slosh+flex+contact body initialized into single-engine
    terminal descent (`h ~ 520 m`) and steps true MuJoCo 6DOF physics with exact 24D
    `build_terminal_rl_obs()` observations and C++20 Dykstra CBF-QP safety projection.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 20}

    def __init__(
        self,
        *,
        mode: str = "rtls",
        cbf_shield: bool = True,
        max_steps: int = 600,
        residual_scale_xy_m_s2: float = 1.8,
        residual_scale_z_m_s2: float = 1.2,
    ) -> None:
        super().__init__()
        if mode not in ("rtls", "asds"):
            raise ValueError(f"DM100Full6DOFEnv supports mode 'rtls' or 'asds', got {mode!r}")
        self.mode = mode
        self.cbf_shield = bool(cbf_shield)
        self.max_steps = int(max_steps)
        self.residual_scale_xy_m_s2 = float(residual_scale_xy_m_s2)
        self.residual_scale_z_m_s2 = float(residual_scale_z_m_s2)
        self.observation_space = _GymBox(
            low=-10.0, high=10.0, shape=(RL_OBS_DIM,), dtype=np.float64
        )
        self.action_space = _GymBox(low=-1.0, high=1.0, shape=(RL_ACT_DIM,), dtype=np.float64)

        self._plant: Any = None
        self._ctrl: Any = None
        self._rng = np.random.default_rng(70201)
        self._step_idx = 0
        self._cbf_interventions = 0
        self._prev_u = np.array([0.0, 0.0, 12.0], dtype=np.float64)
        self._prev_theta_dot = np.zeros(2, dtype=np.float64)

    def _deck_state_now(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.mode == "asds" and self._plant.asds_wave is not None:
            dk = self._plant.asds_wave.evaluate(self._plant.time_s)
            return (
                np.asarray(dk.pos_enu_m, dtype=np.float64),
                np.asarray(dk.vel_enu_m_s, dtype=np.float64),
                np.asarray(dk.normal_enu, dtype=np.float64),
                np.asarray(dk.omega_world_rad_s, dtype=np.float64),
            )
        return (
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )

    def _build_obs(self) -> NDArray[np.float64]:
        from dm100_3d.coords import quat_to_rotmat

        p_com, v_com, q_wxyz, om_b = self._plant.body.get_com_state()
        p_d, v_d, n_d, om_d = self._deck_state_now()
        p_rel = p_com - p_d
        v_rel = v_com - v_d
        h = max(
            0.0,
            float(p_rel[2])
            - (
                self._plant.body.current_mass_props.cg_station_m
                - self._plant.vehicle.landing_gear.foot_station_m
            ),
        )
        r_wb = quat_to_rotmat(q_wxyz)
        tilt_x = float(np.arcsin(np.clip(-r_wb[1, 2], -1.0, 1.0)))
        tilt_y = float(np.arcsin(np.clip(r_wb[0, 2], -1.0, 1.0)))
        mass = float(self._plant.body.current_mass_props.total_mass_kg)
        t_max_1 = self._plant.vehicle.propulsion.sea_level_thrust_n / 7.0
        twr_m = (t_max_1 / max(mass * 9.80665, 1.0)) - 1.0
        return build_terminal_rl_obs(
            p_rel_xy=(float(p_rel[0]), float(p_rel[1])),
            h_vref=h,
            v_rel_xy=(float(v_rel[0]), float(v_rel[1])),
            vz_rel=float(v_rel[2]),
            tilt_x_rad=tilt_x,
            tilt_y_rad=tilt_y,
            omega_body_rad_s=(float(om_b[0]), float(om_b[1]), float(om_b[2])),
            main_propellant_kg=float(self._plant.main_prop_kg),
            twr_margin=twr_m,
            a_dist_est_enu=(0.0, 0.0, 0.0),
            deck_normal_enu=(float(n_d[0]), float(n_d[1]), float(n_d[2])),
            deck_vz_m_s=float(v_d[2]),
            deck_omega_world_rad_s=(float(om_d[0]), float(om_d[1]), float(om_d[2])),
            asds_mode_active=(self.mode == "asds"),
            vertical_body=(h < 22.0),
            gps_blackout=False,
            fdir_fault_active=False,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
        from dm100_3d.sim_3d import MuJoCoPlant3D, Scenario3D, SimConfig3D

        s_int = int(seed) if seed is not None else 70201
        self._rng = np.random.default_rng(s_int)
        self._step_idx = 0
        self._cbf_interventions = 0
        self._prev_u = np.array([0.0, 0.0, 12.0], dtype=np.float64)
        self._prev_theta_dot = np.zeros(2, dtype=np.float64)

        if self.mode == "asds":
            veh = DM100VehicleConfig.dm100_r_asds_v70()
            pv2 = PhysicsV2Config.dm100r_asds_wet_v70(sea_state=3, wave_seed=s_int)
            gv2 = GncV2Config.dm100r_asds_wet_v70()
        else:
            veh = DM100VehicleConfig.dm100_r_v70()
            pv2 = PhysicsV2Config.dm100r_v70()
            gv2 = GncV2Config.dm100r_v70()

        sim_cfg = SimConfig3D(
            physics_v2=pv2,
            gnc_v2=gv2,
            seed=s_int,
            sensor_seed=s_int + 1,
            record_replay=False,
        )
        self._plant = MuJoCoPlant3D(
            vehicle=veh,
            scenario=Scenario3D(name=f"full6dof_{self.mode}", seed=s_int),
            sim_config=sim_cfg,
        )
        # Initialize booster directly in 6DOF single-engine terminal landing burn state
        self._plant.upper_attached = False
        self._plant.on_pad = False
        self._plant.main_prop_kg = 5_400.0
        self._plant.rcs_prop_kg = 180.0
        self._plant.gear_extension = 1.0
        self._plant.fin_extension = 1.0
        self._plant.engine_throttle = 1.0 / 7.0
        self._plant.active_engines = 1
        total_m = veh.booster_dry_mass_kg + self._plant.main_prop_kg + self._plant.rcs_prop_kg
        self._plant.body.update_mass_properties(
            total_m,
            gear_extension=1.0,
            upper_attached=False,
            dual_tank=pv2.dual_tank_slosh,
            rcs_propellant_kg=self._plant.rcs_prop_kg,
            dual_tank_geom=pv2.dual_tank_geometry,
            struts_active=True,
        )
        p_d, _, _, _ = self._deck_state_now()
        p0 = np.array(
            [
                float(p_d[0]) + float(self._rng.uniform(-25.0, 25.0)),
                float(p_d[1]) + float(self._rng.uniform(-25.0, 25.0)),
                float(p_d[2]) + 420.0 + self._plant.body.current_mass_props.cg_station_m,
            ],
            dtype=np.float64,
        )
        v0 = np.array(
            [
                float(self._rng.uniform(-4.0, 4.0)),
                float(self._rng.uniform(-4.0, 4.0)),
                -52.0,
            ],
            dtype=np.float64,
        )
        self._plant.body.set_pose_from_com(
            pos_com_enu_m=p0,
            vel_com_enu_m_s=v0,
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            omega_body_rad_s=np.zeros(3, dtype=np.float64),
        )
        return self._build_obs(), {"mode": self.mode, "physics": "mujoco_6dof"}

    def step(self, action: Any) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        from dm100_3d.coords import quat_to_rotmat

        act = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1.0, 1.0)
        p_com, v_com, q_wxyz, om_b = self._plant.body.get_com_state()
        p_d, v_d, n_d, _ = self._deck_state_now()
        p_rel = p_com - p_d
        v_rel = v_com - v_d
        cg = float(self._plant.body.current_mass_props.cg_station_m)
        h = max(0.0, float(p_rel[2]) - (cg - self._plant.vehicle.landing_gear.foot_station_m))
        mass = float(self._plant.body.current_mass_props.total_mass_kg)
        t_max_1 = self._plant.vehicle.propulsion.sea_level_thrust_n / 7.0
        t_min_1 = t_max_1 * self._plant.vehicle.propulsion.single_engine_min_throttle

        v_ref = sqrt(0.65 * 0.65 + 2.0 * 3.4 * h)
        az_nom = max(0.5 * 9.80665, 3.4 + 2.0 * (-float(v_rel[2]) - v_ref) + 9.80665)
        t_go = max(1.6, 2.0 * h / max(-float(v_rel[2]) + 0.65, 1.4))
        ax_nom = -6.5 * float(p_rel[0]) / (t_go * t_go) - 5.0 * float(v_rel[0]) / t_go
        ay_nom = -6.5 * float(p_rel[1]) / (t_go * t_go) - 5.0 * float(v_rel[1]) / t_go
        u_nom = np.array([ax_nom, ay_nom, az_nom], dtype=np.float64)
        u_cmd = u_nom + np.array(
            [
                act[0] * self.residual_scale_xy_m_s2,
                act[1] * self.residual_scale_xy_m_s2,
                act[2] * self.residual_scale_z_m_s2,
            ],
            dtype=np.float64,
        )

        cbf_intervened = False
        if self.cbf_shield:
            cpp = get_cpp_backend()
            if cpp is not None and hasattr(cpp, "cbf_filter_3d_cpp"):
                res_cbf = cpp.cbf_filter_3d_cpp(
                    (float(u_cmd[0]), float(u_cmd[1]), float(u_cmd[2])),
                    (float(u_nom[0]), float(u_nom[1]), float(u_nom[2])),
                    (float(p_rel[0]), float(p_rel[1])),
                    h,
                    (float(v_rel[0]), float(v_rel[1])),
                    float(v_rel[2]),
                    (0.0, 0.0, 0.0),
                    (float(n_d[0]), float(n_d[1]), float(n_d[2])),
                    9.80665,
                    t_min_1 / mass,
                    t_max_1 / mass,
                    radians(16.0 if h > 10.0 else 3.0),
                    0.65,
                    8.0,
                    0.05,
                    self.mode == "asds",
                    True,
                    (float(self._prev_u[0]), float(self._prev_u[1]), float(self._prev_u[2])),
                    (float(self._prev_theta_dot[0]), float(self._prev_theta_dot[1])),
                )
                u_cmd = np.asarray(res_cbf[0], dtype=np.float64)
                cbf_intervened = bool(res_cbf[1])
                self._prev_theta_dot = np.asarray(res_cbf[10], dtype=np.float64)
                if cbf_intervened:
                    self._cbf_interventions += 1

        u_mag = float(np.linalg.norm(u_cmd))
        thr_n = (
            float(np.clip(u_mag * mass, t_min_1, t_max_1))
            if self._plant.main_prop_kg > 5.0
            else 0.0
        )
        u_dir = (u_cmd / max(u_mag, 1e-6)) if u_mag > 1e-6 else np.array([0.0, 0.0, 1.0])
        self._prev_u = u_dir * (thr_n / mass)

        # Apply physical 6DOF thrust + attitude stabilization torque to real MuJoCo body (5x10 ms)
        r_wb = quat_to_rotmat(q_wxyz)
        zb = r_wb[:, 2]
        att_err = np.cross(zb, u_dir)
        tau_w = 140_000.0 * att_err - 95_000.0 * (r_wb @ om_b)
        f_w = u_dir * thr_n
        dt_sub = 0.01
        for _ in range(5):
            if self.mode == "asds" and self._plant.asds_wave is not None:
                dk = self._plant.asds_wave.evaluate(self._plant.time_s)
                p_cur = self._plant.body.get_com_state()[0]
                self._plant.body.set_asds_state(
                    pos_enu_m=dk.pos_enu_m,
                    vel_enu_m_s=dk.vel_enu_m_s,
                    accel_enu_m_s2=dk.accel_enu_m_s2,
                    quat_wxyz=dk.quat_wxyz,
                    omega_world_rad_s=dk.omega_world_rad_s,
                    alpha_world_rad_s2=dk.alpha_world_rad_s2,
                    upper_attached=False,
                    booster_xy_m=(float(p_cur[0]), float(p_cur[1])),
                )
            self._plant.body.step_physics(
                dt_s=dt_sub,
                force_world_n=f_w,
                torque_world_nm=tau_w,
                gravity_m_s2=9.80665,
            )
            self._plant.time_s += dt_sub
            self._plant.main_prop_kg = max(
                0.0, self._plant.main_prop_kg - (thr_n / (344.0 * 9.80665)) * dt_sub
            )

        self._step_idx += 1
        cs = self._plant.body.sample_contact()
        p_after, v_after, _, _ = self._plant.body.get_com_state()
        p_d2, v_d2, _, _ = self._deck_state_now()
        r_xy = hypot(float(p_after[0] - p_d2[0]), float(p_after[1] - p_d2[1]))
        vz_rel = abs(float(v_after[2] - v_d2[2]))
        v_xy = hypot(float(v_after[0] - v_d2[0]), float(v_after[1] - v_d2[1]))

        terminated = bool(
            cs.any_contact or cs.body_ground_collision or self._plant.main_prop_kg <= 1.0
        )
        truncated = (not terminated) and (self._step_idx >= self.max_steps)
        landed_ok = bool(
            cs.any_contact
            and (not cs.body_ground_collision)
            and r_xy <= 4.0
            and vz_rel <= 2.5
            and v_xy <= 1.0
        )
        reward = -0.01 * (thr_n / t_max_1) - 0.002 * r_xy - (0.05 if cbf_intervened else 0.0)
        if terminated:
            reward += 100.0 if landed_ok else -(15.0 + 2.0 * vz_rel + 0.5 * r_xy)
        info = {
            "mode": self.mode,
            "physics": "mujoco_6dof",
            "pos_err_m": r_xy,
            "vz_rel_m_s": vz_rel,
            "v_xy_m_s": v_xy,
            "propellant_remaining_kg": self._plant.main_prop_kg,
            "any_contact": bool(cs.any_contact),
            "body_ground_collision": bool(cs.body_ground_collision),
            "cbf_intervened": cbf_intervened,
            "landed_ok": landed_ok,
        }
        return self._build_obs(), float(reward), terminated, truncated, info


def register_gym_envs() -> bool:
    """Register DM100-R environments with `gymnasium` when installed."""
    if not _HAS_GYMNASIUM:
        return False
    specs = (
        ("DM100Landing-v0", "dm100_3d.gym_env:DM100LandingEnv", {"mode": "rtls"}),
        ("DM100LandingASDS-v0", "dm100_3d.gym_env:DM100LandingEnv", {"mode": "asds"}),
        ("DM100Full6DOF-v0", "dm100_3d.gym_env:DM100Full6DOFEnv", {"mode": "rtls"}),
    )
    for env_id, entry_point, kwargs in specs:
        if env_id not in gym.envs.registry:
            gym.register(id=env_id, entry_point=entry_point, kwargs=kwargs)
    return True


register_gym_envs()
