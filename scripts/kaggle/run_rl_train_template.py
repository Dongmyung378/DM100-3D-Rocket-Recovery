"""Kaggle GPU PPO Trainer for DM100 3D v3.0.0 3-Way Fair GNC Study.

Runs on the single reusable Kaggle GPU worker (`dm100-3d-gpu-rl-worker-0`, `enable_gpu=true`,
uses Kaggle's pre-installed CUDA PyTorch — NEVER contaminates `requirements-kaggle.lock`).

Trains TWO causal 24->64->64->3 float64 tanh MLP policies under identical environment physics,
identical 24-dim causal observations, and identical aerospace touchdown rewards:
  1. `v3_rl_pure_mlp.json`     : Controller (B) Pure RL PPO replacing GFOLD MPC
  2. `v3_rl_residual_mlp.json` : Controller (C) Hybrid RL Residual + GFOLD MPC + CBF-QP
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_URL = os.environ.get(
    "DM100_REPO_URL",
    "https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git",
)
REPO_REF = os.environ.get("DM100_REPO_REF", "main")
PURE_STEPS = int(os.environ.get("DM100_RL_PURE_STEPS", "4000000"))
RESIDUAL_STEPS = int(os.environ.get("DM100_RL_RESIDUAL_STEPS", "3000000"))
SEED = int(os.environ.get("DM100_RL_SEED", "30301"))

WORK_DIR = Path("/kaggle/working")
REPO_DIR = Path("/tmp/DM100-3D-Rocket-Recovery")


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _checkout_repo(repo_url: str, repo_ref: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    _run(["git", "init"], cwd=dest)
    _run(["git", "remote", "add", "origin", repo_url], cwd=dest)
    _run(["git", "fetch", "--depth", "1", "origin", repo_ref], cwd=dest)
    _run(["git", "checkout", "FETCH_HEAD"], cwd=dest)


def _bootstrap_repo() -> Path:
    if Path("src/dm100_3d/rl/env_terminal.py").exists():
        src_root = Path(".").resolve()
    else:
        _checkout_repo(REPO_URL, REPO_REF, REPO_DIR)
        src_root = REPO_DIR
    sys.path.insert(0, str(src_root / "src"))
    return src_root


class RunningObsNorm:
    """Welford online mean/std normalizer matching MlpPolicyCpp exact float64 formula."""

    def __init__(self, dim: int) -> None:
        self.count = 1e-4
        self.mean = [0.0] * dim
        self.m2 = [1.0] * dim
        import numpy as np

        self._mean = np.zeros(dim, dtype=np.float64)
        self._var = np.ones(dim, dtype=np.float64)

    def update(self, x: Any) -> None:
        import numpy as np

        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = float(x.shape[0])
        delta = batch_mean - self._mean
        tot = self.count + batch_count
        self._mean = self._mean + delta * (batch_count / tot)
        m_a = self._var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * (self.count * batch_count / tot)
        self._var = m2 / tot
        self.count = tot

    @property
    def std(self) -> Any:
        import numpy as np

        return np.sqrt(np.maximum(self._var, 1e-6))

    def normalize(self, x: Any) -> Any:
        import numpy as np

        return np.clip((x - self._mean) / np.maximum(self.std, 1e-6), -10.0, 10.0)


def train_ppo_policy(
    *,
    mode: str,
    total_steps: int,
    seed: int,
    out_path: Path,
    hidden: int = 64,
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn

    from dm100_3d.rl.env_terminal import TerminalEnvConfig, VectorizedTerminalLandingEnv
    from dm100_3d.rl.mlp_policy import RL_ACT_DIM, RL_OBS_DIM, MlpPolicyWeights, save_mlp_weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"\n=== Training PPO mode={mode!r} total_steps={total_steps:,} device={device} ===",
        flush=True,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_envs = 128
    rollout_len = 128
    batch_size = n_envs * rollout_len  # 16,384
    minibatch_size = 1024
    n_epochs = 8
    n_updates = max(1, total_steps // batch_size)
    gamma = 0.995
    gae_lambda = 0.95
    clip_eps = 0.20
    ent_coef = 0.005 if mode == "pure_rl" else 0.002
    vf_coef = 0.5
    max_grad_norm = 0.5
    lr_init = 3e-4 if mode == "pure_rl" else 2e-4

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(RL_OBS_DIM, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.fc3 = nn.Linear(hidden, RL_ACT_DIM)
            self.v1 = nn.Linear(RL_OBS_DIM, hidden)
            self.v2 = nn.Linear(hidden, hidden)
            self.v3 = nn.Linear(hidden, 1)
            init_log_std = -0.7 if mode == "pure_rl" else -1.4
            self.log_std = nn.Parameter(torch.full((RL_ACT_DIM,), init_log_std))

            for layer in (self.fc1, self.fc2, self.v1, self.v2):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)
            # Residual policy starts near delta_rl = 0 (certified v2.3.0 GFOLD MPC!)
            nn.init.orthogonal_(self.fc3.weight, gain=0.01)
            nn.init.zeros_(self.fc3.bias)
            nn.init.orthogonal_(self.v3.weight, gain=1.0)
            nn.init.zeros_(self.v3.bias)

        def forward_mean(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.fc1(x))
            h = torch.tanh(self.fc2(h))
            return torch.tanh(self.fc3(h))

        def value(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.v1(x))
            h = torch.tanh(self.v2(h))
            return self.v3(h).squeeze(-1)

        def act_and_value(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.forward_mean(x)
            std = torch.exp(torch.clamp(self.log_std, -3.5, 0.2))
            dist = torch.distributions.Normal(mean, std)
            raw = dist.sample()
            logp = dist.log_prob(raw).sum(dim=-1)
            val = self.value(x)
            return torch.clamp(raw, -1.0, 1.0), logp, val

        def evaluate(
            self, x: torch.Tensor, act: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.forward_mean(x)
            std = torch.exp(torch.clamp(self.log_std, -3.5, 0.2))
            dist = torch.distributions.Normal(mean, std)
            logp = dist.log_prob(act).sum(dim=-1)
            ent = dist.entropy().sum(dim=-1)
            val = self.value(x)
            return logp, ent, val

    env = VectorizedTerminalLandingEnv(
        TerminalEnvConfig(
            mode=mode,
            n_envs=n_envs,
            curriculum_scale=0.35 if mode == "pure_rl" else 1.0,
            seed=seed,
        )
    )
    obs_norm = RunningObsNorm(RL_OBS_DIM)
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_init, eps=1e-5)

    obs = env.reset()
    obs_norm.update(obs)

    obs_buf = np.zeros((rollout_len, n_envs, RL_OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((rollout_len, n_envs, RL_ACT_DIM), dtype=np.float32)
    logp_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
    rew_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
    done_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
    val_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)

    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for upd in range(1, n_updates + 1):
        frac = upd / float(n_updates)
        # Smooth curriculum ramp for Pure RL over first 40% of updates
        if mode == "pure_rl":
            env.set_curriculum(min(1.0, 0.35 + 0.65 * (frac / 0.40)))
        lr_now = lr_init * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = max(lr_now, 1e-5)

        ep_done = 0.0
        ep_pass = 0.0
        ep_crash = 0.0
        cbf_corr_acc = 0.0

        for step in range(rollout_len):
            obs_n = obs_norm.normalize(obs).astype(np.float32)
            obs_buf[step] = obs_n
            with torch.no_grad():
                xt = torch.from_numpy(obs_n).to(device)
                at, lpt, vt = model.act_and_value(xt)
            a_np = at.cpu().numpy()
            act_buf[step] = a_np
            logp_buf[step] = lpt.cpu().numpy()
            val_buf[step] = vt.cpu().numpy()

            next_obs, rew, done, info = env.step(a_np.astype(np.float64))
            obs_norm.update(next_obs)
            rew_buf[step] = rew.astype(np.float32)
            done_buf[step] = done.astype(np.float32)
            ep_done += info["n_done"]
            ep_pass += info["n_pass"]
            ep_crash += info["n_crash"]
            cbf_corr_acc += info["mean_cbf_corr"]
            obs = next_obs

        # Compute GAE advantages
        with torch.no_grad():
            last_v = (
                model.value(torch.from_numpy(obs_norm.normalize(obs).astype(np.float32)).to(device))
                .cpu()
                .numpy()
            )
        adv_buf = np.zeros_like(rew_buf)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            next_non_term = 1.0 - done_buf[t]
            next_v = last_v if t == rollout_len - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_v * next_non_term - val_buf[t]
            last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, RL_OBS_DIM)).to(device)
        b_act = torch.from_numpy(act_buf.reshape(-1, RL_ACT_DIM)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv_buf.reshape(-1)).to(device)
        b_ret = torch.from_numpy(ret_buf.reshape(-1)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        idxs = np.arange(batch_size)
        for _ in range(n_epochs):
            np.random.shuffle(idxs)
            for start in range(0, batch_size, minibatch_size):
                mb = torch.from_numpy(idxs[start : start + minibatch_size]).to(device)
                new_logp, ent, new_v = model.evaluate(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_logp - b_logp[mb])
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        pass_rate = ep_pass / max(ep_done, 1.0)
        crash_rate = ep_crash / max(ep_done, 1.0)
        mean_rew = float(np.mean(rew_buf))
        if upd == 1 or upd % 10 == 0 or upd == n_updates:
            elapsed = time.perf_counter() - t_start
            steps_done = upd * batch_size
            rec = {
                "update": float(upd),
                "steps": float(steps_done),
                "pass_rate": float(pass_rate),
                "crash_rate": float(crash_rate),
                "mean_step_reward": mean_rew,
                "mean_cbf_corr": float(cbf_corr_acc / rollout_len),
                "elapsed_s": float(elapsed),
            }
            history.append(rec)
            print(
                f"[{mode:10s}] upd={upd:3d}/{n_updates} steps={steps_done:8,d} "
                f"pass={100 * pass_rate:5.1f}% crash={100 * crash_rate:4.1f}% "
                f"rew={mean_rew:+6.3f} cbf={rec['mean_cbf_corr']:.3f} t={elapsed:5.1f}s",
                flush=True,
            )

    # Extract exact IEEE-754 float64 MLP weights matching C++20 MlpPolicyCpp
    sd = {k: v.detach().cpu().to(torch.float64).numpy() for k, v in model.state_dict().items()}
    weights = MlpPolicyWeights(
        obs_mean=obs_norm._mean.astype(np.float64),
        obs_std=obs_norm.std.astype(np.float64),
        w1=sd["fc1.weight"],
        b1=sd["fc1.bias"],
        w2=sd["fc2.weight"],
        b2=sd["fc2.bias"],
        w3=sd["fc3.weight"],
        b3=sd["fc3.bias"],
        metadata={
            "mode": mode,
            "total_steps": int(n_updates * batch_size),
            "seed": seed,
            "device": str(device),
            "final_pass_rate": history[-1]["pass_rate"] if history else 0.0,
            "final_crash_rate": history[-1]["crash_rate"] if history else 0.0,
            "train_wall_s": time.perf_counter() - t_start,
        },
    )
    save_mlp_weights(out_path, weights)
    print(
        f"[OK] Saved float64 MLP weights -> {out_path} ({out_path.stat().st_size:,} B)", flush=True
    )
    return {"mode": mode, "weights_path": str(out_path), "history": history}


def main() -> None:
    _bootstrap_repo()
    out_dir = WORK_DIR / "dm100_3d_rl_outputs" if WORK_DIR.exists() else Path("artifacts/rl_models")
    out_dir.mkdir(parents=True, exist_ok=True)

    res_pure = train_ppo_policy(
        mode="pure_rl",
        total_steps=PURE_STEPS,
        seed=SEED,
        out_path=out_dir / "v3_rl_pure_mlp.json",
    )
    res_hybrid = train_ppo_policy(
        mode="hybrid_cbf",
        total_steps=RESIDUAL_STEPS,
        seed=SEED + 100,
        out_path=out_dir / "v3_rl_residual_mlp.json",
    )
    curves_path = out_dir / "v3_rl_training_curves.json"
    curves_path.write_text(
        json.dumps({"pure_rl": res_pure, "hybrid_cbf": res_hybrid}, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] Wrote training curves -> {curves_path}", flush=True)


if __name__ == "__main__":
    main()
