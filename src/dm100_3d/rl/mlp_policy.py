"""Pure NumPy float64 mirror of `cpp/include/dm100/fsw/mlp_policy.hpp`.

Provides bit-aligned (< 1e-13) float64 inference, causal 24-dim terminal observation
construction, and zero-PyTorch JSON/NPZ weight serialization for Kaggle CPU deployment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

RL_OBS_DIM = 24
RL_ACT_DIM = 3
RL_MAX_HIDDEN = 128


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def build_terminal_rl_obs(
    *,
    p_rel_xy: tuple[float, float],
    h_vref: float,
    v_rel_xy: tuple[float, float],
    vz_rel: float,
    tilt_x_rad: float,
    tilt_y_rad: float,
    omega_body_rad_s: tuple[float, float, float],
    main_propellant_kg: float,
    twr_margin: float,
    a_dist_est_enu: tuple[float, float, float],
    deck_normal_enu: tuple[float, float, float],
    deck_vz_m_s: float,
    deck_omega_world_rad_s: tuple[float, float, float],
    asds_mode_active: bool,
    vertical_body: bool,
    gps_blackout: bool,
    fdir_fault_active: bool,
) -> NDArray[np.float64]:
    """Build causal 24-dim observation vector matching C++20 `build_terminal_rl_obs()`."""
    obs = np.zeros(RL_OBS_DIM, dtype=np.float64)
    obs[0] = _clamp(float(p_rel_xy[0]) / 100.0, -10.0, 10.0)
    obs[1] = _clamp(float(p_rel_xy[1]) / 100.0, -10.0, 10.0)
    obs[2] = _clamp(float(h_vref) / 1_000.0, -0.5, 5.0)
    obs[3] = _clamp(float(v_rel_xy[0]) / 30.0, -10.0, 10.0)
    obs[4] = _clamp(float(v_rel_xy[1]) / 30.0, -10.0, 10.0)
    obs[5] = _clamp(float(vz_rel) / 150.0, -5.0, 2.0)
    obs[6] = _clamp(float(tilt_x_rad) / 0.30, -5.0, 5.0)
    obs[7] = _clamp(float(tilt_y_rad) / 0.30, -5.0, 5.0)
    obs[8] = _clamp(float(omega_body_rad_s[0]) / 0.30, -5.0, 5.0)
    obs[9] = _clamp(float(omega_body_rad_s[1]) / 0.30, -5.0, 5.0)
    obs[10] = _clamp(float(omega_body_rad_s[2]) / 0.30, -5.0, 5.0)
    obs[11] = _clamp(float(main_propellant_kg) / 8_000.0, 0.0, 4.0)
    obs[12] = _clamp(float(twr_margin), -1.0, 5.0)
    obs[13] = _clamp(float(a_dist_est_enu[0]) / 3.0, -5.0, 5.0)
    obs[14] = _clamp(float(a_dist_est_enu[1]) / 3.0, -5.0, 5.0)
    obs[15] = _clamp(float(a_dist_est_enu[2]) / 3.0, -5.0, 5.0)
    obs[16] = _clamp(float(deck_normal_enu[0]) / 0.10, -5.0, 5.0) if asds_mode_active else 0.0
    obs[17] = _clamp(float(deck_normal_enu[1]) / 0.10, -5.0, 5.0) if asds_mode_active else 0.0
    obs[18] = _clamp(float(deck_vz_m_s) / 1.5, -5.0, 5.0) if asds_mode_active else 0.0
    obs[19] = (
        _clamp(float(deck_omega_world_rad_s[0]) / 0.08, -5.0, 5.0) if asds_mode_active else 0.0
    )
    obs[20] = (
        _clamp(float(deck_omega_world_rad_s[1]) / 0.08, -5.0, 5.0) if asds_mode_active else 0.0
    )
    obs[21] = 1.0 if asds_mode_active else 0.0
    obs[22] = 1.0 if vertical_body else 0.0
    obs[23] = (0.5 if gps_blackout else 0.0) + (0.5 if fdir_fault_active else 0.0)
    return obs


@dataclass(frozen=True, slots=True)
class MlpPolicyWeights:
    obs_mean: NDArray[np.float64]  # [obs_dim]
    obs_std: NDArray[np.float64]  # [obs_dim]
    w1: NDArray[np.float64]  # [h1, obs_dim]
    b1: NDArray[np.float64]  # [h1]
    w2: NDArray[np.float64]  # [h2, h1]
    b2: NDArray[np.float64]  # [h2]
    w3: NDArray[np.float64]  # [act_dim, h2]
    b3: NDArray[np.float64]  # [act_dim]
    metadata: dict[str, Any] | None = None

    @property
    def obs_dim(self) -> int:
        return int(self.w1.shape[1])

    @property
    def hidden1(self) -> int:
        return int(self.w1.shape[0])

    @property
    def hidden2(self) -> int:
        return int(self.w2.shape[0])

    @property
    def act_dim(self) -> int:
        return int(self.w3.shape[0])

    def is_valid(self) -> bool:
        if not (1 <= self.obs_dim <= RL_OBS_DIM and 1 <= self.act_dim <= RL_ACT_DIM):
            return False
        if not (1 <= self.hidden1 <= RL_MAX_HIDDEN and 1 <= self.hidden2 <= RL_MAX_HIDDEN):
            return False
        arrays = (
            self.obs_mean,
            self.obs_std,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            self.w3,
            self.b3,
        )
        return all(bool(np.all(np.isfinite(a))) for a in arrays)


class MlpPolicy3D:
    """Float64 2-hidden-layer tanh MLP matching C++20 `MlpPolicyCpp` to < 1e-13."""

    def __init__(self, weights: MlpPolicyWeights | None = None) -> None:
        self._w = weights if (weights is not None and weights.is_valid()) else None

    @property
    def loaded(self) -> bool:
        return self._w is not None

    def forward(self, raw_obs: NDArray[np.float64]) -> tuple[tuple[float, float, float], bool]:
        if self._w is None:
            return (0.0, 0.0, 0.0), False
        w = self._w
        x_in = np.asarray(raw_obs, dtype=np.float64)[: w.obs_dim]
        if not bool(np.all(np.isfinite(x_in))):
            return (0.0, 0.0, 0.0), False
        inv_s = 1.0 / np.maximum(w.obs_std, 1e-6)
        x = np.clip((x_in - w.obs_mean) * inv_s, -10.0, 10.0)
        z1 = np.tanh(w.w1 @ x + w.b1)
        z2 = np.tanh(w.w2 @ z1 + w.b2)
        y = np.tanh(w.w3 @ z2 + w.b3)
        if not bool(np.all(np.isfinite(y))):
            return (0.0, 0.0, 0.0), False
        return (float(y[0]), float(y[1]), float(y[2])), True


def save_mlp_weights(path: str | Path, weights: MlpPolicyWeights) -> Path:
    """Save float64 MLP weights to `.npz` or `.json` (zero-PyTorch portable format)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".npz":
        np.savez_compressed(
            p,
            obs_mean=np.asarray(weights.obs_mean, dtype=np.float64),
            obs_std=np.asarray(weights.obs_std, dtype=np.float64),
            w1=np.asarray(weights.w1, dtype=np.float64),
            b1=np.asarray(weights.b1, dtype=np.float64),
            w2=np.asarray(weights.w2, dtype=np.float64),
            b2=np.asarray(weights.b2, dtype=np.float64),
            w3=np.asarray(weights.w3, dtype=np.float64),
            b3=np.asarray(weights.b3, dtype=np.float64),
            metadata_json=np.asarray(json.dumps(weights.metadata or {})),
        )
    else:
        payload = {
            "schema": "dm100_3d_mlp_policy_v3",
            "obs_mean": weights.obs_mean.tolist(),
            "obs_std": weights.obs_std.tolist(),
            "w1": weights.w1.tolist(),
            "b1": weights.b1.tolist(),
            "w2": weights.w2.tolist(),
            "b2": weights.b2.tolist(),
            "w3": weights.w3.tolist(),
            "b3": weights.b3.tolist(),
            "metadata": weights.metadata or {},
        }
        p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return p


def load_mlp_weights(path: str | Path) -> MlpPolicyWeights:
    """Load float64 MLP weights from `.npz` or `.json`."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as d:
            meta_raw = str(d["metadata_json"]) if "metadata_json" in d.files else "{}"
            return MlpPolicyWeights(
                obs_mean=np.asarray(d["obs_mean"], dtype=np.float64),
                obs_std=np.asarray(d["obs_std"], dtype=np.float64),
                w1=np.asarray(d["w1"], dtype=np.float64),
                b1=np.asarray(d["b1"], dtype=np.float64),
                w2=np.asarray(d["w2"], dtype=np.float64),
                b2=np.asarray(d["b2"], dtype=np.float64),
                w3=np.asarray(d["w3"], dtype=np.float64),
                b3=np.asarray(d["b3"], dtype=np.float64),
                metadata=json.loads(meta_raw),
            )
    payload = json.loads(p.read_text(encoding="utf-8"))
    return MlpPolicyWeights(
        obs_mean=np.asarray(payload["obs_mean"], dtype=np.float64),
        obs_std=np.asarray(payload["obs_std"], dtype=np.float64),
        w1=np.asarray(payload["w1"], dtype=np.float64),
        b1=np.asarray(payload["b1"], dtype=np.float64),
        w2=np.asarray(payload["w2"], dtype=np.float64),
        b2=np.asarray(payload["b2"], dtype=np.float64),
        w3=np.asarray(payload["w3"], dtype=np.float64),
        b3=np.asarray(payload["b3"], dtype=np.float64),
        metadata=payload.get("metadata") or {},
    )
