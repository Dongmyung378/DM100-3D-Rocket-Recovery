"""Full-flight 6DOF CPU timing profiler for DM100 3D v2.2.0 Amdahl Data Gate.

Measures exact wall-time breakdown of one complete ~575 s closed-loop 6DOF flight
(all 8 phases including contact ncon > 0 and 2 Hz Clarabel GFOLD MPC) without
modifying physics or GNC numerics. Designed to run on free Kaggle CPU workers.

Usage:
  python scripts/profile_flight_3d.py --scenario edgev2-01-nominal-v2 --out-json profile.json
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
from pathlib import Path
from time import perf_counter
from typing import Any

import mujoco

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import GncV2Config, PhysicsV2Config
from dm100_3d.sim_3d import SimConfig3D, run_flight_3d
from dm100_3d.validation_suites import get_validation_suite


def _bucket_for_func(filename: str, funcname: str) -> str:
    f = filename.replace("\\", "/").lower()
    if "clarabel" in f or "mpc_gfold_3d" in f:
        return "clarabel_mpc"
    if "mj_step" in funcname or "mj_setconst" in funcname or "mj_forward" in funcname:
        return "mujoco_c_api"
    if "plant_mujoco" in f:
        return "plant_mujoco_py"
    if "guidance_3d" in f:
        return "guidance_3d_py"
    if "allocation_3d" in f:
        return "allocation_3d_py"
    if "fdir_3d" in f:
        return "fdir_3d_py"
    if "mekf" in f or "notch_filter" in f:
        return "mekf_notch_py"
    if "sim_3d" in f:
        return "sim_3d_loop_py"
    if "physics/" in f:
        return "physics_py_wrappers"
    if "_dm100_cpp" in f or "cpp" in funcname:
        return "cpp20_kernels"
    if "numpy" in f or "scipy" in f:
        return "numpy_scipy"
    return "other_python"


def profile_scenario(scenario_name: str, suite: str = "edge-v2") -> dict[str, Any]:
    cases = {c.name: c for c in get_validation_suite(suite)}
    if scenario_name not in cases:
        raise ValueError(f"Scenario {scenario_name!r} not found in suite {suite!r}")
    scen = cases[scenario_name]
    phys_v2 = scen.physics_v2 if scen.physics_v2 is not None else PhysicsV2Config.full_v2()
    gnc_v2 = GncV2Config.full_v2()

    # Instrument direct MuJoCo C API entrypoints to get exact self-time even under cProfile
    mj_timers = {"mj_step": 0.0, "mj_setConst": 0.0, "mj_forward": 0.0, "mj_contactForce": 0.0}
    mj_counts = {k: 0 for k in mj_timers}
    orig_fns = {k: getattr(mujoco, k) for k in mj_timers}

    def _wrap(name: str):
        fn = orig_fns[name]

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            t0 = perf_counter()
            res = fn(*args, **kwargs)
            mj_timers[name] += perf_counter() - t0
            mj_counts[name] += 1
            return res

        return wrapped

    for name in mj_timers:
        setattr(mujoco, name, _wrap(name))

    try:
        # Unprofiled wall time first? No, run single flight with lightweight cProfile + timers
        pr = cProfile.Profile()
        t_start = perf_counter()
        pr.enable()
        summary, _ = run_flight_3d(
            scen,
            sim_config=SimConfig3D(
                record_replay=False,
                seed=scen.seed,
                sensor_seed=scen.seed + 1000,
                physics_v2=phys_v2,
                gnc_v2=gnc_v2,
            ),
        )
        pr.disable()
        wall_s = perf_counter() - t_start
    finally:
        for name, fn in orig_fns.items():
            setattr(mujoco, name, fn)

    ps = pstats.Stats(pr)
    buckets: dict[str, float] = {}
    top_self: list[dict[str, Any]] = []
    for (fname, lineno, func), (_cc, nc, tt, ct, _callers) in ps.stats.items():
        b = _bucket_for_func(fname, func)
        buckets[b] = buckets.get(b, 0.0) + float(tt)
        top_self.append(
            {
                "func": f"{Path(fname).name}:{lineno}:{func}",
                "calls": int(nc),
                "self_s": float(tt),
                "cum_s": float(ct),
            }
        )
    top_self.sort(key=lambda x: x["self_s"], reverse=True)
    top_cum = sorted(top_self, key=lambda x: x["cum_s"], reverse=True)

    mj_total = sum(mj_timers.values())
    clarabel_s = buckets.get("clarabel_mpc", 0.0)
    cpp_avail = get_cpp_backend() is not None

    buf = io.StringIO()
    ps.stream = buf
    ps.sort_stats("tottime").print_stats(25)

    return {
        "scenario": scenario_name,
        "suite": suite,
        "cpp_backend_active": cpp_avail,
        "requirements_passed": bool(summary.get("requirements_passed")),
        "position_error_m": float(summary.get("position_error_m", 0.0)),
        "flight_time_s": float(summary.get("flight_time_s", 0.0)),
        "profiled_wall_s": wall_s,
        "mujoco_c_api_s": mj_timers,
        "mujoco_c_api_calls": mj_counts,
        "mujoco_c_api_total_s": mj_total,
        "mujoco_pct": 100.0 * mj_total / max(wall_s, 1e-9),
        "clarabel_mpc_pct": 100.0 * clarabel_s / max(wall_s, 1e-9),
        "amdahl_floor_s": mj_total + clarabel_s,
        "amdahl_max_speedup_over_v211": wall_s / max(mj_total + clarabel_s, 1e-9),
        "buckets_self_s": dict(sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)),
        "top25_self": top_self[:25],
        "top25_cum": top_cum[:25],
        "cprofile_top25_text": buf.getvalue(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile one full 6DOF flight for v2.2.0.")
    parser.add_argument("--suite", default="edge-v2")
    parser.add_argument("--scenario", default="edge3d-01-calm-nominal")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    res = profile_scenario(args.scenario, suite=args.suite)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"Profiled {args.scenario}: wall={res['profiled_wall_s']:.2f}s | "
        f"MuJoCo C={res['mujoco_c_api_total_s']:.2f}s ({res['mujoco_pct']:.1f}%) | "
        f"Clarabel={res['buckets_self_s'].get('clarabel_mpc', 0.0):.2f}s "
        f"({res['clarabel_mpc_pct']:.1f}%) | "
        f"Amdahl max speedup={res['amdahl_max_speedup_over_v211']:.1f}x"
    )


if __name__ == "__main__":
    main()
