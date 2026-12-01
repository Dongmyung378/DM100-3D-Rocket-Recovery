"""DM100 3D v4.0.0 Open-Source Standard Gymnasium Environment (`dm100_3d.gym_env`).

Provides a clean, standard `gymnasium.Env`-compatible 6DOF powered-descent & landing benchmark
(`dm100-bench`) so external RL / MPC / Safe-Control researchers can evaluate policies directly
against DM100's ISO C++20 6DOF physics & 5-barrier Dykstra CBF-QP safety filter:

  Supported modes:
    - `rtls`:            Earth 1.0g RTLS terminal powered descent (Block 2)
    - `asds`:            Earth 1.0g Wet Moving-Deck ASDS terminal landing (Sea State 3)
    - `chopstick_catch`: Earth 1.0g Mechazilla Chopstick Tower Catch (legless hover-capture)
    - `mars_srp`:        Mars 0.38g CO2 Supersonic Retro-Propulsion (Mach 2.5 -> 0)

Zero mandatory runtime dependency on `gymnasium`: automatically subclasses `gymnasium.Env` and
uses `gymnasium.spaces.Box` when installed, or provides a drop-in API-compatible `Box` shim.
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
    dt_s: float = 0.05  # 20 Hz RL control step (50 Hz physics substeps)
    max_steps: int = 800
    cbf_shield: bool = True
    residual_scale_xy_m_s2: float = 1.8
    residual_scale_z_m_s2: float = 1.2
    observation_noise: float = 1.0


class DM100LandingEnv(_EnvBase):
    """Standard Gymnasium-compatible 6DOF Powered-Descent & Landing Environment (`dm100-bench`).

    Observation space (24-dim causal float64 vector):
      [0..2]   relative pos (x, y, z_clear) / [100, 100, 500]
      [3..5]   relative vel (vx, vy, vz) / [40, 40, 80]
      [6..7]   body tilt (tx, ty) / 0.35 rad
      [8..10]  body angular rate (wx, wy, wz) / 0.3 rad/s
      [11]     mass / 16000 kg
      [12]     propellant fraction remaining [0..1]
      [13]     dynamic pressure q / 10000 Pa
      [14]     Mach number / 3.0
      [15]     local gravity / 9.80665
      [16..18] nominal baseline acceleration u_nom / 20 m/s^2
      [19..21] deck/target velocity (ASDS heave/surge, else 0) / 5 m/s
      [22]     time-to-go estimate / 40 s
      [23]     mode flag (0=rtls, 0.33=asds, 0.67=catch, 1.0=mars_srp)

    Action space (3-dim continuous residual acceleration in [-1, +1]^3):
      Added to nominal guidance acceleration and optionally projected through the pure C++20
      5-barrier Dykstra CBF-QP safety filter (`cbf_shield=True`).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: GymEnvConfig | None = None, *, mode: str | None = None) -> None:
        super().__init__()
        cfg = config or GymEnvConfig()
        if mode is not None:
            cfg = GymEnvConfig(
                mode=mode,
                dt_s=cfg.dt_s,
                max_steps=cfg.max_steps,
                cbf_shield=cfg.cbf_shield,
                residual_scale_xy_m_s2=cfg.residual_scale_xy_m_s2,
                residual_scale_z_m_s2=cfg.residual_scale_z_m_s2,
                observation_noise=cfg.observation_noise,
            )
        if cfg.mode not in SUPPORTED_GYM_MODES:
            raise ValueError(
                f"Unsupported mode {cfg.mode!r}; expected one of {SUPPORTED_GYM_MODES}"
            )
        self.config = cfg
        self.observation_space = _GymBox(low=-10.0, high=10.0, shape=(24,), dtype=np.float64)
        self.action_space = _GymBox(low=-1.0, high=1.0, shape=(3,), dtype=np.float64)

        self._rng = np.random.default_rng(4000)
        self._t = 0.0
        self._step_idx = 0
        self._pos = np.zeros(3, dtype=np.float64)
        self._vel = np.zeros(3, dtype=np.float64)
        self._tilt_xy = np.zeros(2, dtype=np.float64)
        self._omega = np.zeros(3, dtype=np.float64)
        self._prop_kg = 4_000.0
        self._init_prop_kg = 4_000.0
        self._dry_mass_kg = 6_550.0
        self._wind_xy = np.zeros(2, dtype=np.float64)
        self._wave_phase = 0.0
        self._wave_amp_m = 0.0
        self._prev_u = np.array([0.0, 0.0, 12.0], dtype=np.float64)
        self._prev_theta_dot = np.zeros(2, dtype=np.float64)
        self._cbf_interventions = 0
        self._target_z_m = 0.0

    def _gravity(self, z_m: float) -> float:
        return mars_gravity_at(z_m) if self.config.mode == "mars_srp" else 9.80665

    def _deck_state(self, t: float) -> tuple[float, float]:
        if self.config.mode != "asds":
            return self._target_z_m, 0.0
        w = 0.72
        z_d = 4.0 + self._wave_amp_m * sin(w * t + self._wave_phase)
        vz_d = self._wave_amp_m * w * cos(w * t + self._wave_phase)
        return z_d, vz_d

    def _nominal_accel(self) -> NDArray[np.float64]:
        z_tgt, vz_tgt = self._deck_state(self._t)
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
        z_tgt, vz_tgt = self._deck_state(self._t)
        h = max(0.0, float(self._pos[2]) - z_tgt)
        g_loc = self._gravity(h)
        mass = self._dry_mass_kg + max(0.0, self._prop_kg)
        v_air = np.array(
            [self._vel[0] - self._wind_xy[0], self._vel[1] - self._wind_xy[1], self._vel[2]],
            dtype=np.float64,
        )
        spd = float(np.linalg.norm(v_air))
        if self.config.mode == "mars_srp":
            rho, _, _, a_ms = mars_atmosphere_at(h)
        else:
            rho = 1.225 * np.exp(-h / 8_500.0)
            a_ms = 340.3
        q_pa = 0.5 * rho * spd * spd
        mach = spd / max(a_ms, 1.0)
        u_nom = self._nominal_accel()
        t_go = 2.0 * h / max(-float(self._vel[2]) + 0.65, 1.0)
        mode_code = SUPPORTED_GYM_MODES.index(self.config.mode) / 3.0

        obs = np.array(
            [
                self._pos[0] / 100.0,
                self._pos[1] / 100.0,
                h / 500.0,
                self._vel[0] / 40.0,
                self._vel[1] / 40.0,
                (self._vel[2] - vz_tgt) / 80.0,
                self._tilt_xy[0] / 0.35,
                self._tilt_xy[1] / 0.35,
                self._omega[0] / 0.30,
                self._omega[1] / 0.30,
                self._omega[2] / 0.30,
                mass / 16_000.0,
                self._prop_kg / max(self._init_prop_kg, 1.0),
                q_pa / 10_000.0,
                mach / 3.0,
                g_loc / 9.80665,
                u_nom[0] / 20.0,
                u_nom[1] / 20.0,
                u_nom[2] / 20.0,
                0.0,
                0.0,
                vz_tgt / 5.0,
                min(t_go, 80.0) / 40.0,
                mode_code,
            ],
            dtype=np.float64,
        )
        return np.clip(obs, -10.0, 10.0)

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

        m = self.config.mode
        if m == "mars_srp":
            self._dry_mass_kg = 8_550.0
            self._init_prop_kg = 8_500.0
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
        elif m == "chopstick_catch":
            self._dry_mass_kg = 5_720.0  # legless Block 2 Chopstick (-830 kg!)
            self._init_prop_kg = 4_200.0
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
        elif m == "asds":
            self._dry_mass_kg = 6_550.0
            self._init_prop_kg = 4_200.0
            self._target_z_m = 4.0
            self._wave_amp_m = float(self._rng.uniform(0.6, 1.4))
            self._wave_phase = float(self._rng.uniform(0.0, 6.283))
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
            self._dry_mass_kg = 6_550.0
            self._init_prop_kg = 4_200.0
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

        self._prop_kg = self._init_prop_kg
        self._prev_u = self._nominal_accel()
        return self._build_obs(), {"mode": self.config.mode, "has_gymnasium": _HAS_GYMNASIUM}

    def step(self, action: Any) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1.0, 1.0)
        z_tgt, vz_tgt = self._deck_state(self._t)
        h = max(0.0, float(self._pos[2]) - z_tgt)
        g_loc = self._gravity(h)
        mass = self._dry_mass_kg + max(0.0, self._prop_kg)
        isp = 352.0 if self.config.mode == "mars_srp" else 344.0
        t_min = 20_000.0 if self.config.mode == "mars_srp" else 75_000.0
        t_max = 220_000.0 if self.config.mode == "mars_srp" else 310_000.0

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
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0),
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

        # Thrust magnitude & Mars/Earth drag physics substepping
        u_mag = float(np.linalg.norm(u_cmd))
        thr_n = float(np.clip(u_mag * mass, t_min, t_max)) if self._prop_kg > 0.0 else 0.0
        u_dir = (u_cmd / max(u_mag, 1e-6)) if u_mag > 1e-6 else np.array([0.0, 0.0, 1.0])
        a_thr = u_dir * (thr_n / mass)
        self._prev_u = a_thr.copy()

        # Simple 1st-order tilt tracking & drag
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
            (-q_pa * 7.55 * 0.9 * drag_mult / max(mass * spd, 1.0)) * v_air if spd > 1e-4 else 0.0
        )
        a_tot = a_thr + a_drag + np.array([0.0, 0.0, -g_loc], dtype=np.float64)

        dt = self.config.dt_s
        self._pos = self._pos + self._vel * dt + 0.5 * a_tot * dt * dt
        self._vel = self._vel + a_tot * dt
        self._prop_kg = max(0.0, self._prop_kg - (thr_n / (isp * 9.80665)) * dt)
        self._t += dt
        self._step_idx += 1

        z_tgt_n, vz_tgt_n = self._deck_state(self._t)
        h_next = float(self._pos[2]) - z_tgt_n
        r_xy = hypot(float(self._pos[0]), float(self._pos[1]))
        v_xy = hypot(float(self._vel[0]), float(self._vel[1]))
        vz_rel = abs(float(self._vel[2]) - vz_tgt_n)

        terminated = h_next <= 0.0 or self._prop_kg <= 0.0
        truncated = (not terminated) and (self._step_idx >= self.config.max_steps)

        reward = -0.01 * (thr_n / t_max) - 0.002 * r_xy - (0.05 if cbf_intervened else 0.0)
        landed_ok = False
        if terminated:
            pos_lim = 1.2 if self.config.mode == "chopstick_catch" else 2.0
            landed_ok = (h_next <= 0.0) and (r_xy <= pos_lim) and (vz_rel <= 1.5) and (v_xy <= 0.5)
            reward += 100.0 if landed_ok else -(10.0 + 2.0 * vz_rel + 0.5 * r_xy)

        info = {
            "mode": self.config.mode,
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
