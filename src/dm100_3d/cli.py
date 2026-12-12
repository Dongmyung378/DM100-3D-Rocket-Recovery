"""DM100-R 3D v7.0 Command-Line Interface (`dm100-run`, `dm100-eval`, `dm100-bench`, `dm100-web`).

Provides 1-line execution of certified DM100-R missions, validation suites, external
Safe-RL/GNC controller benchmarking (`dm100-bench`), and local Web 3D explorer preview.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.gym_env import DM100Full6DOFEnv, DM100LandingEnv
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def _load_policy_callable(spec: str | None) -> Callable[[np.ndarray], np.ndarray]:
    """Load an external controller `module:func` or default to zero-residual nominal+CBF."""
    if not spec or spec == "nominal":
        return lambda _obs: np.zeros(3, dtype=np.float64)
    if ":" not in spec:
        raise ValueError(f"Expected policy spec 'module.path:callable', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name)
    if not callable(fn):
        raise TypeError(f"Loaded object {spec!r} is not callable")
    return fn


def run_benchmark(
    *,
    mode: str = "rtls",
    episodes: int = 10,
    seed: int = 70000,
    cbf_shield: bool = True,
    full_6dof: bool = False,
    policy_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Score any causal 24D-obs -> 3D-action controller on the standardized DM100-R benchmark."""
    fn = policy_fn or (lambda _obs: np.zeros(3, dtype=np.float64))
    env: Any = (
        DM100Full6DOFEnv(mode=mode, cbf_shield=cbf_shield)
        if full_6dof
        else DM100LandingEnv(mode=mode, cbf_shield=cbf_shield)
    )
    landed = 0
    pos_errs: list[float] = []
    vz_errs: list[float] = []
    rewards: list[float] = []
    cbf_counts: list[int] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_rew = 0.0
        info: dict[str, Any] = {}
        for _ in range(800):
            act = np.asarray(fn(obs), dtype=np.float64).reshape(3)
            obs, rew, term, trunc, info = env.step(act)
            ep_rew += float(rew)
            if term or trunc:
                break
        if info.get("landed_ok"):
            landed += 1
        pos_errs.append(float(info.get("pos_err_m", 0.0)))
        vz_errs.append(float(info.get("vz_rel_m_s", 0.0)))
        rewards.append(ep_rew)
        cbf_counts.append(int(info.get("cbf_interventions", 0)))

    return {
        "benchmark": "dm100-bench-v70",
        "mode": mode,
        "env": "DM100Full6DOFEnv" if full_6dof else "DM100LandingEnv",
        "cbf_shield": bool(cbf_shield),
        "episodes": episodes,
        "success_count": landed,
        "success_rate": round(landed / max(episodes, 1), 4),
        "mean_pos_err_m": round(float(np.mean(pos_errs)), 4),
        "p95_pos_err_m": round(float(np.percentile(pos_errs, 95)), 4),
        "mean_vz_m_s": round(float(np.mean(vz_errs)), 4),
        "mean_reward": round(float(np.mean(rewards)), 3),
        "mean_cbf_interventions": round(float(np.mean(cbf_counts)), 2),
    }


def main_run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dm100-run", description="Run a DM100-R v7.0 6DOF flight.")
    ap.add_argument("--mode", choices=["rtls", "asds"], default="rtls")
    ap.add_argument("--sea-state", type=int, default=3)
    ap.add_argument("--seed", type=int, default=70001)
    ap.add_argument("--record-replay", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "asds":
        veh = DM100VehicleConfig.dm100_r_asds_v70()
        pv2 = PhysicsV2Config.dm100r_asds_wet_v70(sea_state=args.sea_state, wave_seed=args.seed)
        gv2 = GncV2Config.dm100r_asds_wet_v70()
    else:
        veh = DM100VehicleConfig.dm100_r_v70()
        pv2 = PhysicsV2Config.dm100r_v70()
        gv2 = GncV2Config.dm100r_v70()

    scen = Scenario3D(
        name=f"cli_{args.mode}_s{args.seed}", seed=args.seed, physics_v2=pv2, gnc_v2=gv2
    )
    cfg = SimConfig3D(
        record_replay=args.record_replay,
        seed=args.seed,
        sensor_seed=args.seed + 1000,
        physics_v2=pv2,
        gnc_v2=gv2,
    )
    summary, _ = run_flight_3d(scenario=scen, vehicle=veh, sim_config=cfg)
    payload = {
        "outcome": summary["outcome"],
        "requirements_passed": summary["requirements_passed"],
        "flight_time_s": summary["flight_time_s"],
        "main_remaining_kg": summary["main_remaining_kg"],
        "rcs_remaining_kg": summary["rcs_remaining_kg"],
        "v70_physics_metrics": summary.get("v70_physics_metrics"),
    }
    txt = json.dumps(payload, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if summary["outcome"] == "landed" else 1


def main_eval(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dm100-eval", description="Run DM100-R validation suites.")
    ap.add_argument("--suite", default="edge-3d")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/eval_cli"))
    args, extra = ap.parse_known_args(argv)
    from scripts.evaluate_3d import main as suite_main

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_argv = [
        "evaluate_3d.py",
        "--suite",
        str(args.suite),
        "--workers",
        str(args.workers),
        "--out-json",
        str(out_dir / f"results_{args.suite}.json"),
        *extra,
    ]
    prev_argv = sys.argv
    try:
        sys.argv = eval_argv
        suite_main()
    finally:
        sys.argv = prev_argv
    return 0


def main_bench(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dm100-bench", description="Benchmark a causal GNC/Safe-RL controller on DM100-R."
    )
    ap.add_argument(
        "--mode", choices=["rtls", "asds", "chopstick_catch", "mars_srp"], default="rtls"
    )
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=70000)
    ap.add_argument("--policy", default="nominal", help="Callable spec 'module:fn' or 'nominal'")
    ap.add_argument("--no-cbf", action="store_true", help="Disable C++20 Dykstra CBF shield")
    ap.add_argument("--full-6dof", action="store_true", help="Use real MuJoCo DM100Full6DOFEnv")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    policy_fn = _load_policy_callable(args.policy)
    report = run_benchmark(
        mode=args.mode,
        episodes=args.episodes,
        seed=args.seed,
        cbf_shield=not args.no_cbf,
        full_6dof=args.full_6dof,
        policy_fn=policy_fn,
    )
    txt = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def main_web(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dm100-web", description="Serve DM100-R Web 3D Explorer.")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--dir", type=Path, default=Path("docs/web"))
    args = ap.parse_args(argv)

    root = args.dir.resolve()
    if not root.exists():
        print(f"Web directory not found: {root}", file=sys.stderr)
        return 1

    class _Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, directory=str(root), **kw)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), _Handler)
    print(f"Serving DM100-R Web Explorer at http://127.0.0.1:{args.port}/ ({root})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
