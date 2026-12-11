"""Example: score a custom causal 24D-observation controller with `dm100-bench`."""

from __future__ import annotations

import numpy as np

from dm100_3d.cli import run_benchmark


def damped_residual_policy(obs_24d: np.ndarray) -> np.ndarray:
    """Example causal residual controller matching C++20 `build_terminal_rl_obs()` indices."""
    px_norm, py_norm = float(obs_24d[0]), float(obs_24d[1])
    vx_norm, vy_norm = float(obs_24d[3]), float(obs_24d[4])
    return np.clip(
        np.array([-0.25 * px_norm - 0.35 * vx_norm, -0.25 * py_norm - 0.35 * vy_norm, 0.0]),
        -1.0,
        1.0,
    )


def main() -> None:
    report = run_benchmark(
        mode="rtls",
        episodes=5,
        seed=70000,
        cbf_shield=True,
        policy_fn=damped_residual_policy,
    )
    print("dm100-bench report:", report)


if __name__ == "__main__":
    main()
