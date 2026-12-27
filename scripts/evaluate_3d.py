"""Headless sharded 3D validation runner with crash-safe JSONL resume checkpointing.

Designed for multi-kernel Kaggle CPU offload (`--workers 4 --shard k/N --resume ...`)
and optionally exports frozen 50 Hz `dm100_replay_3d_v1`/`v2` JSON replays for explicit allowlists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np  # noqa: E402

from dm100_3d._backend import active_backend_name, get_cpp_backend, use_cpp_full_engine  # noqa: E402
from dm100_3d.config import (  # noqa: E402
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
    remap_asds_anchor_for_dm100_r,
)
from dm100_3d.replay import export_replay_json  # noqa: E402
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d  # noqa: E402
from dm100_3d.validation_suites import (  # noqa: E402
    SUPPORTED_SUITES,
    get_validation_suite,
    select_shard_indexed,
)

HERO_REPLAY_CASES = frozenset(
    {
        "edge3d-01-calm-nominal",
        "edge3d-29-combined-crosswind-roll-imu",
    }
)


def _resolve_vehicle(preset: str) -> DM100VehicleConfig:
    if preset == "legacy":
        return DM100VehicleConfig()
    if preset == "block2":
        return DM100VehicleConfig.block2()
    if preset == "chopstick_block2":
        return DM100VehicleConfig.chopstick_block2()
    if preset == "dm100_r":
        return DM100VehicleConfig.dm100_r()
    if preset == "dm100_r_asds":
        return DM100VehicleConfig.dm100_r_asds()
    if preset == "dm100_r_v53":
        return DM100VehicleConfig.dm100_r_v53()
    if preset == "dm100_r_v70":
        return DM100VehicleConfig.dm100_r_v70()
    if preset == "dm100_r_asds_v70":
        return DM100VehicleConfig.dm100_r_asds_v70()
    if preset == "dm100_r_v82":
        return DM100VehicleConfig.dm100_r_v82()
    if preset == "dm100_r_asds_v82":
        return DM100VehicleConfig.dm100_r_asds_v82()
    if preset == "dm100_r_v90":
        return DM100VehicleConfig.dm100_r_v90()
    if preset == "dm100_r_asds_v90":
        return DM100VehicleConfig.dm100_r_asds_v90()
    if preset == "dm100_r_v100":
        return DM100VehicleConfig.dm100_r_v100()
    if preset == "dm100_r_asds_v100":
        return DM100VehicleConfig.dm100_r_asds_v100()
    raise ValueError(f"Unknown vehicle preset: {preset!r}")


def _resolve_physics_v2(preset: str) -> PhysicsV2Config:
    if preset == "legacy":
        return PhysicsV2Config()
    if preset == "m1":
        return PhysicsV2Config.m1_preset()
    if preset == "m2":
        return PhysicsV2Config.m2_preset()
    if preset == "full":
        return PhysicsV2Config.full_v2()
    if preset == "asds":
        return PhysicsV2Config.asds_v23()
    if preset == "block2":
        return PhysicsV2Config.block2_v31()
    if preset == "asds_wet":
        return PhysicsV2Config.asds_wet_v31()
    if preset == "full_v32":
        return PhysicsV2Config.full_v32()
    if preset == "chopstick_v40":
        return PhysicsV2Config.chopstick_v40()
    if preset == "dm100r_asds_wet_v60":
        return PhysicsV2Config.dm100r_asds_wet_v60()
    if preset == "dm100r_v65":
        return PhysicsV2Config.full_v32()
    if preset == "dm100r_asds_wet_v65":
        return PhysicsV2Config.dm100r_asds_wet_v60()
    if preset == "dm100r_v70":
        return PhysicsV2Config.dm100r_v70()
    if preset == "dm100r_asds_wet_v70":
        return PhysicsV2Config.dm100r_asds_wet_v70()
    if preset == "dm100r_v82":
        return PhysicsV2Config.dm100r_v82()
    if preset == "dm100r_asds_wet_v82":
        return PhysicsV2Config.dm100r_asds_wet_v82()
    if preset == "dm100r_v100":
        return PhysicsV2Config.dm100r_v100()
    if preset == "dm100r_asds_wet_v100":
        return PhysicsV2Config.dm100r_asds_wet_v100()
    raise ValueError(f"Unknown physics v2 preset: {preset!r}")


def _resolve_gnc_v2(preset: str) -> GncV2Config:
    if preset == "legacy":
        return GncV2Config()
    if preset == "m1":
        return GncV2Config.m1_preset()
    if preset == "m2":
        return GncV2Config.m2_preset()
    if preset == "full":
        return GncV2Config.full_v2()
    if preset == "asds":
        return GncV2Config.asds_v23()
    if preset == "block2":
        return GncV2Config.block2_v31()
    if preset == "asds_wet":
        return GncV2Config.asds_wet_v31()
    if preset == "full_v32":
        return GncV2Config.full_v32()
    if preset == "chopstick_v40":
        return GncV2Config.chopstick_v40()
    if preset == "dm100r_asds_wet_v60":
        return GncV2Config.dm100r_asds_wet_v60()
    if preset == "dm100r_v65":
        return GncV2Config.dm100r_v65()
    if preset == "dm100r_asds_wet_v65":
        return GncV2Config.dm100r_asds_wet_v65()
    if preset == "dm100r_v70":
        return GncV2Config.dm100r_v70()
    if preset == "dm100r_asds_wet_v70":
        return GncV2Config.dm100r_asds_wet_v70()
    if preset == "dm100r_v82":
        return GncV2Config.dm100r_v82()
    if preset == "dm100r_asds_wet_v82":
        return GncV2Config.dm100r_asds_wet_v82()
    if preset == "dm100r_v100":
        return GncV2Config.dm100r_v100()
    if preset == "dm100r_asds_wet_v100":
        return GncV2Config.dm100r_asds_wet_v100()
    if preset == "dm100r_v110":
        return GncV2Config.dm100r_v110()
    if preset == "dm100r_asds_wet_v110":
        return GncV2Config.dm100r_asds_wet_v110()
    if preset == "dm100r_v120":
        return GncV2Config.dm100r_v120()
    if preset == "dm100r_asds_wet_v120":
        return GncV2Config.dm100r_asds_wet_v120()
    raise ValueError(f"Unknown gnc v2 preset: {preset!r}")


def _derive_sensor_seed(case_seed: int, *, physics_preset: str, case_index: int) -> int:
    if physics_preset == "legacy":
        return case_seed + 1000
    ss = np.random.SeedSequence([int(case_seed), int(case_index), 202601])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _run_one(
    payload: tuple[Any, ...],
) -> dict[str, Any]:
    (
        scen,
        case_idx,
        replay_dir_str,
        replay_allowlist,
        phys_preset,
        gnc_preset,
        strict_fsw_isolation,
        rl_mode,
        rl_weights,
        cbf_enabled,
        vehicle_preset,
    ) = payload
    want_replay = replay_dir_str is not None and scen.name in replay_allowlist
    t0 = perf_counter()
    try:
        if scen.expected_mission_mode == "MARS_SRP":
            from dm100_3d.physics.v40_nextgen import MarsSrpScenario3D, run_mars_srp_3d

            md = dict((scen.suite_metadata or {}).get("mars_scenario", {}))
            msc = MarsSrpScenario3D(
                name=scen.name,
                metadata=dict(scen.suite_metadata or {}),
                **md,
            )
            summary, _trace = run_mars_srp_3d(msc, record_trace=False)
            summary["wall_time_s"] = perf_counter() - t0
            summary["vehicle_preset"] = vehicle_preset
            summary["physics_v2_preset"] = phys_preset
            summary["gnc_v2_preset"] = gnc_preset
            summary["backend"] = active_backend_name()
            summary["cpp_full_engine"] = use_cpp_full_engine()
            return summary
        vehicle = _resolve_vehicle(vehicle_preset)
        if scen.physics_v2 is not None and phys_preset != "legacy":
            phys_v2 = scen.physics_v2
            if phys_preset in ("block2", "asds_wet"):
                phys_v2 = replace(
                    phys_v2,
                    use_crush_core_gear=True,
                    use_hydraulic_lockout=True,
                    tps_thermal_enabled=(
                        True
                        if (vehicle_preset == "dm100_r" and phys_preset == "asds_wet")
                        else phys_v2.tps_thermal_enabled
                    ),
                )
            elif phys_preset in ("full_v32", "dm100r_v65"):
                if phys_v2.asds_enabled:
                    phys_v2 = replace(
                        phys_v2,
                        use_crush_core_gear=True,
                        use_hydraulic_lockout=True,
                        tps_thermal_enabled=True,
                    )
                else:
                    phys_v2 = replace(
                        phys_v2,
                        use_crush_core_gear=True,
                        use_hydraulic_lockout=True,
                        hold_down_enabled=True,
                        tower_clearance_enabled=True,
                        ullage_enabled=True,
                        pogo_enabled=True,
                        transonic_cp_jump_enabled=True,
                        tps_thermal_enabled=True,
                        fts_corridor_enabled=True,
                    )
            elif phys_preset in ("dm100r_asds_wet_v60", "dm100r_asds_wet_v65"):
                phys_v2 = replace(
                    phys_v2,
                    use_crush_core_gear=True,
                    use_hydraulic_lockout=True,
                    tps_thermal_enabled=True,
                )
            elif phys_preset in ("dm100r_v70", "dm100r_v82", "dm100r_v100"):
                phys_v2 = replace(
                    phys_v2,
                    use_crush_core_gear=True,
                    use_hydraulic_lockout=True,
                    use_v100_mr_gear=(phys_preset == "dm100r_v100"),
                    hold_down_enabled=not phys_v2.asds_enabled,
                    tower_clearance_enabled=not phys_v2.asds_enabled,
                    ullage_enabled=not phys_v2.asds_enabled,
                    pogo_enabled=not phys_v2.asds_enabled,
                    transonic_cp_jump_enabled=not phys_v2.asds_enabled,
                    tps_thermal_enabled=True,
                    fts_corridor_enabled=not phys_v2.asds_enabled,
                    use_v70_global_env=True,
                    use_philox_rng=True,
                    use_v70_ocean_physics=True,
                )
            elif phys_preset in ("dm100r_asds_wet_v70", "dm100r_asds_wet_v82", "dm100r_asds_wet_v100"):
                phys_v2 = replace(
                    phys_v2,
                    use_crush_core_gear=True,
                    use_hydraulic_lockout=True,
                    use_v100_mr_gear=(phys_preset == "dm100r_asds_wet_v100"),
                    tps_thermal_enabled=True,
                    use_v70_global_env=True,
                    use_philox_rng=True,
                    use_v70_ocean_physics=True,
                    asds_swell_hs_m=0.45,
                    asds_use_stokes_2nd_order=True,
                )
            elif phys_preset == "chopstick_v40":
                phys_v2 = replace(
                    phys_v2,
                    use_crush_core_gear=False,
                    use_hydraulic_lockout=False,
                    hold_down_enabled=True,
                    tower_clearance_enabled=True,
                    ullage_enabled=True,
                    pogo_enabled=True,
                    transonic_cp_jump_enabled=True,
                    tps_thermal_enabled=True,
                    fts_corridor_enabled=True,
                    chopstick_catch_enabled=True,
                )
        else:
            phys_v2 = _resolve_physics_v2(phys_preset)
        if scen.gnc_v2 is not None and gnc_preset != "legacy":
            gnc_v2 = scen.gnc_v2
            if gnc_preset in ("block2", "asds_wet"):
                gnc_v2 = replace(gnc_v2, use_block2_margin_hardening=True)
            elif gnc_preset == "full_v32":
                gnc_v2 = replace(
                    gnc_v2,
                    use_block2_margin_hardening=True,
                    use_hold_down_sequencer=True,
                    use_ullage_sequencer=True,
                    use_sensor_fdir=True,
                )
            elif gnc_preset in ("dm100r_v65", "dm100r_v70", "dm100r_v82", "dm100r_v100", "dm100r_v110", "dm100r_v120"):
                v70_ff = gnc_preset in ("dm100r_v70", "dm100r_v82", "dm100r_v100", "dm100r_v110", "dm100r_v120")
                v82_zh = gnc_preset in ("dm100r_v82", "dm100r_v100", "dm100r_v110", "dm100r_v120")
                v100_gnc = gnc_preset in ("dm100r_v100", "dm100r_v110", "dm100r_v120")
                v110_gnc = gnc_preset in ("dm100r_v110", "dm100r_v120")
                v120_gnc = gnc_preset == "dm100r_v120"
                if gnc_v2.use_asds_landing:
                    gnc_v2 = replace(
                        gnc_v2,
                        use_block2_margin_hardening=True,
                        use_sensor_fdir=True,
                        use_native_cpp_mpc=True,
                        use_3rate_avionics=True,
                        use_v65_allocator=True,
                        use_v65_numerical_hardening=True,
                        use_v65_thermo_prop=True,
                        use_v65_smooth_gnc=True,
                        use_v65_autonomy_fdir=True,
                        use_v70_ground_vortex_ff=v70_ff,
                        use_v82_zerohover_glide=v82_zh,
                        use_v100_sota_gnc=v100_gnc,
                        use_v100_mr_gear=v100_gnc,
                        use_v100_200hz_sprt_fdir=v100_gnc,
                        use_v110_general_gnc=v110_gnc,
                        use_v120_clean_gnc=v120_gnc,
                        cbf_enabled=(True if v100_gnc else gnc_v2.cbf_enabled),
                    )
                else:
                    gnc_v2 = replace(
                        gnc_v2,
                        use_block2_margin_hardening=True,
                        use_hold_down_sequencer=True,
                        use_ullage_sequencer=True,
                        use_sensor_fdir=True,
                        use_native_cpp_mpc=True,
                        use_3rate_avionics=True,
                        use_v65_allocator=True,
                        use_v65_numerical_hardening=True,
                        use_v65_thermo_prop=True,
                        use_v65_smooth_gnc=True,
                        use_v65_autonomy_fdir=True,
                        use_v70_ground_vortex_ff=v70_ff,
                        use_v82_zerohover_glide=v82_zh,
                        use_v100_sota_gnc=v100_gnc,
                        use_v100_mr_gear=v100_gnc,
                        use_v100_200hz_sprt_fdir=v100_gnc,
                        use_v110_general_gnc=v110_gnc,
                        use_v120_clean_gnc=v120_gnc,
                        cbf_enabled=(True if v100_gnc else gnc_v2.cbf_enabled),
                    )
            elif gnc_preset in ("dm100r_asds_wet_v70", "dm100r_asds_wet_v82", "dm100r_asds_wet_v100", "dm100r_asds_wet_v110", "dm100r_asds_wet_v120"):
                v100_asds_gnc = gnc_preset in ("dm100r_asds_wet_v100", "dm100r_asds_wet_v110", "dm100r_asds_wet_v120")
                v110_asds_gnc = gnc_preset in ("dm100r_asds_wet_v110", "dm100r_asds_wet_v120")
                v120_asds_gnc = gnc_preset == "dm100r_asds_wet_v120"
                gnc_v2 = replace(
                    gnc_v2,
                    use_block2_margin_hardening=True,
                    use_sensor_fdir=True,
                    use_native_cpp_mpc=True,
                    use_3rate_avionics=True,
                    use_v65_allocator=True,
                    use_v65_numerical_hardening=True,
                    use_v65_thermo_prop=True,
                    use_v65_smooth_gnc=True,
                    use_v65_autonomy_fdir=True,
                    use_v70_ground_vortex_ff=True,
                    use_v82_zerohover_glide=(gnc_preset in ("dm100r_asds_wet_v82", "dm100r_asds_wet_v100", "dm100r_asds_wet_v110", "dm100r_asds_wet_v120")),
                    use_v100_sota_gnc=v100_asds_gnc,
                    use_v100_mr_gear=v100_asds_gnc,
                    use_v100_200hz_sprt_fdir=v100_asds_gnc,
                    use_v110_general_gnc=v110_asds_gnc,
                    use_v120_clean_gnc=v120_asds_gnc,
                    cbf_enabled=(True if v100_asds_gnc else gnc_v2.cbf_enabled),
                )
            elif gnc_preset == "dm100r_asds_wet_v65":
                gnc_v2 = replace(
                    gnc_v2,
                    use_block2_margin_hardening=True,
                    use_native_cpp_mpc=True,
                    use_3rate_avionics=True,
                    use_v65_allocator=True,
                    use_v65_numerical_hardening=True,
                    use_v65_thermo_prop=True,
                    use_v65_smooth_gnc=True,
                    use_v65_autonomy_fdir=True,
                )
            elif gnc_preset == "chopstick_v40":
                gnc_v2 = replace(
                    gnc_v2,
                    use_block2_margin_hardening=True,
                    use_hold_down_sequencer=True,
                    use_ullage_sequencer=True,
                    use_sensor_fdir=True,
                    use_chopstick_catch=True,
                )
        else:
            gnc_v2 = _resolve_gnc_v2(gnc_preset)
        # v5.1.0 / v8.2 DM100-R natural ballistic ASDS station (288 km RTLS-cfg / 315 km ASDS-cfg)
        if (
            vehicle_preset in ("dm100_r", "dm100_r_v82", "dm100_r_v90", "dm100_r_v100")
            and (phys_v2.asds_enabled or gnc_v2.use_asds_landing)
            and abs(float(phys_v2.asds_anchor_xy_m[0]) - 358_000.0) <= 30_000.0
        ):
            new_anchor = remap_asds_anchor_for_dm100_r(phys_v2.asds_anchor_xy_m)
            phys_v2 = replace(phys_v2, asds_anchor_xy_m=new_anchor)
            gnc_v2 = replace(gnc_v2, asds_anchor_xy_m=new_anchor)
        elif (
            vehicle_preset in ("dm100_r_asds_v82", "dm100_r_asds_v90", "dm100_r_asds_v100")
            and (phys_v2.asds_enabled or gnc_v2.use_asds_landing)
            and abs(float(phys_v2.asds_anchor_xy_m[0]) - 358_000.0) <= 30_000.0
        ):
            dx_a = float(phys_v2.asds_anchor_xy_m[0]) - 358_000.0
            dy_a = float(phys_v2.asds_anchor_xy_m[1]) - (-5_600.0)
            new_anchor = (315_000.0 + dx_a, -4_800.0 + dy_a)
            phys_v2 = replace(phys_v2, asds_anchor_xy_m=new_anchor)
            gnc_v2 = replace(gnc_v2, asds_anchor_xy_m=new_anchor)
        if rl_mode != "none" or cbf_enabled:
            gnc_v2 = replace(
                gnc_v2,
                rl_mode=rl_mode,
                rl_weights_path=rl_weights,
                cbf_enabled=bool(cbf_enabled or rl_mode == "hybrid_cbf"),
            )
        sensor_seed = _derive_sensor_seed(
            scen.seed, physics_preset=phys_preset, case_index=case_idx
        )
        summary, frames = run_flight_3d(
            scen,
            vehicle=vehicle,
            sim_config=SimConfig3D(
                record_replay=want_replay,
                seed=scen.seed,
                sensor_seed=sensor_seed,
                physics_v2=phys_v2,
                gnc_v2=gnc_v2,
                strict_fsw_isolation=strict_fsw_isolation,
            ),
        )
        summary["wall_time_s"] = perf_counter() - t0
        summary["vehicle_preset"] = vehicle_preset
        summary["physics_v2_preset"] = phys_preset
        summary["gnc_v2_preset"] = gnc_preset
        summary["strict_fsw_isolation"] = strict_fsw_isolation
        summary["backend"] = active_backend_name()
        summary["cpp_full_engine"] = use_cpp_full_engine()
        if want_replay and replay_dir_str is not None:
            out_path = Path(replay_dir_str) / f"{scen.name}_50hz.json"
            export_replay_json(frames, out_path, metadata=summary)
            summary["replay_exported_path"] = str(out_path)
        return summary
    except Exception as exc:  # pragma: no cover - crash guard for cloud shards
        return {
            "version": "dm100_3d_mujoco",
            "scenario": scen.name,
            "outcome": "worker_exception",
            "requirements_passed": False,
            "criteria": {},
            "failed_criteria": ["worker_exception"],
            "error": repr(exc),
            "traceback": traceback.format_exc(limit=8),
            "wall_time_s": perf_counter() - t0,
            "physics_v2_preset": phys_preset,
            "gnc_v2_preset": gnc_preset,
        }


def _resolve_repo_ref() -> str:
    repo_ref_env = os.environ.get("DM100_REPO_REF", "").strip()
    if repo_ref_env:
        return repo_ref_env
    try:
        import subprocess

        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return sha
    except Exception:
        return ""


def load_checkpoint(
    path: Path,
    *,
    expected_meta: dict[str, Any] | None = None,
    repair_corrupt_tail: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load JSONL checkpoint with L16.4 header metadata validation & corrupt-tail recovery."""
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    valid_lines: list[str] = []
    truncated_tail = False
    for idx, raw in enumerate(raw_lines):
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            if repair_corrupt_tail and idx == len(raw_lines) - 1:
                truncated_tail = True
                break
            raise
        if not isinstance(item, dict):
            raise ValueError(f"Invalid checkpoint entry on line {idx + 1} of {path}")
        if item.get("_checkpoint_header"):
            if expected_meta is not None:
                for key in (
                    "repo_ref",
                    "suite",
                    "shard",
                    "physics_v2_preset",
                    "gnc_v2_preset",
                    "vehicle_preset",
                    "fsw_abi_version",
                ):
                    exp_v = expected_meta.get(key)
                    got_v = item.get(key)
                    if exp_v not in (None, "") and got_v not in (None, "") and exp_v != got_v:
                        raise ValueError(
                            f"Checkpoint metadata mismatch for '{key}' in {path}: "
                            f"expected {exp_v!r}, got {got_v!r}"
                        )
            valid_lines.append(line)
            continue
        done[str(item["scenario"])] = item
        valid_lines.append(line)
    if truncated_tail:
        path.write_text(
            ("\n".join(valid_lines) + "\n") if valid_lines else "",
            encoding="utf-8",
        )
    return done


def write_checkpoint_header(path: Path, meta: dict[str, Any]) -> None:
    """Write L16.4 metadata header on line 1 when initializing a fresh JSONL checkpoint."""
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = {"_checkpoint_header": True, **meta}
    path.write_text(json.dumps(hdr, separators=(",", ":")) + "\n", encoding="utf-8")


def check_regression_against_baseline(
    report: dict[str, Any], baseline: dict[str, Any], *, max_rel_degradation: float = 0.10
) -> list[str]:
    """Return list of regression violations comparing report vs a golden baseline JSON."""
    violations: list[str] = []
    if float(report.get("pass_rate", 0.0)) < float(baseline.get("pass_rate", 1.0)) - 1e-9:
        violations.append(
            f"pass_rate dropped: {report.get('pass_rate'):.4f} < {baseline.get('pass_rate'):.4f}"
        )
    for key in (
        "max_position_error_m",
        "max_tilt_deg",
        "max_roll_deg",
        "max_angular_acceleration_deg_s2",
    ):
        b_val = baseline.get(key)
        r_val = report.get(key)
        if b_val is not None and r_val is not None:
            bf = float(b_val)
            rf = float(r_val)
            if bf > 1e-9 and rf > bf * (1.0 + max_rel_degradation):
                violations.append(
                    f"{key} regressed by {(rf / bf - 1.0) * 100.0:.1f}% ({bf:.4g} -> {rf:.4g})"
                )
    return violations


def summarize_results(
    results: list[dict[str, Any]],
    *,
    suite: str,
    shard: str,
    physics_v2_preset: str = "legacy",
    gnc_v2_preset: str = "legacy",
) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("requirements_passed"))
    failed_cases = [
        {"scenario": r["scenario"], "outcome": r["outcome"], "failed": r.get("failed_criteria", [])}
        for r in results
        if not r.get("requirements_passed")
    ]

    def _max_field(key: str, *, exclude_aborts: bool = False) -> float | None:
        vals = [
            float(r[key])
            for r in results
            if r.get(key) is not None
            and (not exclude_aborts or str(r.get("outcome", "")) != "splashdown_abort")
        ]
        return max(vals) if vals else None

    def _min_field(key: str) -> float | None:
        vals = [float(r[key]) for r in results if r.get(key) is not None]
        return min(vals) if vals else None

    cpp_mod = get_cpp_backend()
    abi_ver = int(cpp_mod.fsw_abi_version()) if cpp_mod is not None else 420
    return {
        "schema": "dm100_3d_validation_v2"
        if (physics_v2_preset != "legacy" or gnc_v2_preset != "legacy")
        else "dm100_3d_validation_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fsw_abi_version": abi_ver,
        "suite": suite,
        "shard": shard,
        "physics_v2_preset": physics_v2_preset,
        "gnc_v2_preset": gnc_v2_preset,
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": (passed / total) if total > 0 else 0.0,
        "min_safety_margin": _min_field("min_safety_margin"),
        "failed_cases": failed_cases,
        "max_position_error_m": _max_field("position_error_m", exclude_aborts=True),
        "max_vertical_foot_speed_m_s": _max_field("vertical_foot_speed_m_s"),
        "max_horizontal_foot_speed_m_s": _max_field("horizontal_foot_speed_m_s"),
        "max_tilt_deg": _max_field("tilt_deg"),
        "max_dynamic_pressure_pa": _max_field("peak_dynamic_pressure_pa"),
        "max_heat_flux_w_m2": _max_field("peak_heat_flux_w_m2"),
        "max_angular_rate_deg_s": _max_field("peak_angular_rate_deg_s"),
        "max_angular_acceleration_deg_s2": _max_field("peak_angular_acceleration_deg_s2"),
        "max_roll_deg": _max_field("peak_roll_deg"),
        "max_fin_hinge_nm": _max_field("peak_fin_hinge_nm"),
        "results": sorted(results, key=lambda r: str(r["scenario"])),
    }


def select_indexed_shard_cases(
    all_cases: list[Scenario3D],
    shard: str,
    *,
    cases_filter: frozenset[str] | None = None,
    legacy_shard_seed: bool = False,
) -> list[tuple[int, Scenario3D]]:
    """Select shard cases paired with deterministic seed index.

    Default (`legacy_shard_seed=False`) pairs every case with its global suite index,
    guaranteeing bit-exact shard invariance across any shard count (`--shards 1/3/4/20`).
    """
    indexed = select_shard_indexed(all_cases, shard)
    if legacy_shard_seed:
        indexed = [(local_idx, case) for local_idx, (_, case) in enumerate(indexed)]
    if cases_filter is not None:
        indexed = [(seed_idx, case) for seed_idx, case in indexed if case.name in cases_filter]
    return indexed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sharded DM100 3D headless validation suite.")
    parser.add_argument("--suite", default="edge-3d", choices=list(SUPPORTED_SUITES))
    parser.add_argument("--shard", default="0/1", help="Shard spec '<index>/<total>'")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path, default=None, help="JSONL checkpoint path")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--export-replays-dir", type=Path, default=None)
    parser.add_argument(
        "--replay-cases",
        default=None,
        help="Comma-separated scenario allowlist for 50 Hz replay export (defaults to hero cases)",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="Optional comma-separated scenario name allowlist (preserves global sensor seeds)",
    )
    parser.add_argument(
        "--legacy-shard-seed",
        action="store_true",
        help="Use legacy shard-local case_index for sensor_seed (reproduces v2.0.0 archives)",
    )
    parser.add_argument(
        "--vehicle-preset",
        default="legacy",
        choices=[
            "legacy",
            "block2",
            "chopstick_block2",
            "dm100_r",
            "dm100_r_asds",
            "dm100_r_v53",
            "dm100_r_v70",
            "dm100_r_asds_v70",
            "dm100_r_v82",
            "dm100_r_asds_v82",
            "dm100_r_v90",
            "dm100_r_asds_v90",
            "dm100_r_v100",
            "dm100_r_asds_v100",
        ],
        help="Vehicle preset: legacy, block2, chopstick_block2, dm100_r, dm100_r_asds, dm100_r_v53",
    )
    parser.add_argument(
        "--physics-v2-preset",
        default="legacy",
        choices=[
            "legacy",
            "m1",
            "m2",
            "full",
            "asds",
            "block2",
            "asds_wet",
            "full_v32",
            "chopstick_v40",
            "dm100r_asds_wet_v60",
            "dm100r_v65",
            "dm100r_asds_wet_v65",
            "dm100r_v70",
            "dm100r_asds_wet_v70",
            "dm100r_v82",
            "dm100r_asds_wet_v82",
            "dm100r_v100",
            "dm100r_asds_wet_v100",
        ],
        help="PhysicsV2Config preset",
    )
    parser.add_argument(
        "--gnc-v2-preset",
        default="legacy",
        choices=[
            "legacy",
            "m1",
            "m2",
            "full",
            "asds",
            "block2",
            "asds_wet",
            "full_v32",
            "chopstick_v40",
            "dm100r_asds_wet_v60",
            "dm100r_v65",
            "dm100r_asds_wet_v65",
            "dm100r_v70",
            "dm100r_asds_wet_v70",
            "dm100r_v82",
            "dm100r_asds_wet_v82",
            "dm100r_v100",
            "dm100r_asds_wet_v100",
            "dm100r_v110",
            "dm100r_asds_wet_v110",
            "dm100r_v120",
            "dm100r_asds_wet_v120",
        ],
        help="GncV2Config preset",
    )
    parser.add_argument(
        "--strict-fsw-isolation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce v2.2 strict SIL isolation (use --no-strict-fsw-isolation for v2.1.1 parity)",
    )
    parser.add_argument(
        "--rl-mode",
        default="none",
        choices=["none", "pure_rl", "hybrid_cbf"],
        help="v3.0.0 AI-Hybrid GNC controller mode (none | pure_rl | hybrid_cbf)",
    )
    parser.add_argument(
        "--rl-weights",
        default="",
        help="Path to float64 MLP policy JSON/NPZ file when --rl-mode != none",
    )
    parser.add_argument(
        "--cbf",
        action="store_true",
        help="Enable pure C++20 CBF-QP safety filter independently or with hybrid_cbf",
    )
    parser.add_argument(
        "--case-timeout-s",
        type=float,
        default=900.0,
        help="Per-case future timeout [s] to guard cloud shard hangs",
    )
    parser.add_argument(
        "--fail-on-failure",
        action="store_true",
        help="Exit with non-zero code (1) if any scenario fails requirements (L16.4)",
    )
    parser.add_argument(
        "--regression-baseline",
        type=Path,
        default=None,
        help="Optional baseline report JSON; exits with code 2 on >10%% metric regression (L16.4)",
    )
    args = parser.parse_args()

    all_cases = get_validation_suite(args.suite)
    cases_filter = (
        frozenset(s.strip() for s in args.cases.split(",") if s.strip())
        if args.cases is not None and args.cases.strip()
        else None
    )
    shard_indexed = select_indexed_shard_cases(
        all_cases,
        args.shard,
        cases_filter=cases_filter,
        legacy_shard_seed=args.legacy_shard_seed,
    )
    shard_cases = [c for _, c in shard_indexed]
    cpp_mod_hdr = get_cpp_backend()
    abi_ver_hdr = int(cpp_mod_hdr.fsw_abi_version()) if cpp_mod_hdr is not None else 420
    repo_ref_now = _resolve_repo_ref()
    ckpt_meta: dict[str, Any] = {
        "repo_ref": repo_ref_now,
        "suite": args.suite,
        "shard": args.shard,
        "physics_v2_preset": args.physics_v2_preset,
        "gnc_v2_preset": args.gnc_v2_preset,
        "vehicle_preset": args.vehicle_preset,
        "fsw_abi_version": abi_ver_hdr,
    }
    completed = (
        load_checkpoint(args.resume, expected_meta=ckpt_meta) if args.resume is not None else {}
    )
    if args.resume is not None:
        write_checkpoint_header(args.resume, ckpt_meta)
    pending = [(seed_idx, c) for seed_idx, c in shard_indexed if c.name not in completed]

    replay_allowlist = (
        frozenset(s.strip() for s in args.replay_cases.split(",") if s.strip())
        if args.replay_cases is not None
        else HERO_REPLAY_CASES
    )

    print(
        f"[DM100-3D] suite={args.suite} shard={args.shard} "
        f"phys_v2={args.physics_v2_preset} gnc_v2={args.gnc_v2_preset} "
        f"total={len(shard_cases)} resumed={len(completed)} pending={len(pending)} "
        f"workers={args.workers}",
        flush=True,
    )

    t0 = perf_counter()
    replay_dir_str = str(args.export_replays_dir) if args.export_replays_dir is not None else None
    if args.resume is not None:
        args.resume.parent.mkdir(parents=True, exist_ok=True)

    if pending:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(
                    _run_one,
                    (
                        c,
                        idx,
                        replay_dir_str,
                        replay_allowlist,
                        args.physics_v2_preset,
                        args.gnc_v2_preset,
                        args.strict_fsw_isolation,
                        args.rl_mode,
                        args.rl_weights,
                        args.cbf,
                        args.vehicle_preset,
                    ),
                ): c.name
                for idx, c in pending
            }
            for fut in as_completed(futs):
                scen_name = futs[fut]
                try:
                    res = fut.result(timeout=args.case_timeout_s)
                except Exception as exc:
                    res = {
                        "version": "dm100_3d_mujoco",
                        "scenario": scen_name,
                        "outcome": "worker_future_error",
                        "requirements_passed": False,
                        "criteria": {},
                        "failed_criteria": ["worker_future_error"],
                        "error": repr(exc),
                        "wall_time_s": 0.0,
                        "physics_v2_preset": args.physics_v2_preset,
                        "gnc_v2_preset": args.gnc_v2_preset,
                    }
                completed[str(res["scenario"])] = res
                if args.resume is not None:
                    with args.resume.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(res, separators=(",", ":")) + "\n")
                status = (
                    "PASS"
                    if res.get("requirements_passed")
                    else f"FAIL {res.get('failed_criteria')}"
                )
                pos_err = res.get("position_error_m")
                pos_str = f"{pos_err:.3f}m" if isinstance(pos_err, (int, float)) else str(pos_err)
                roll_deg = res.get("peak_roll_deg")
                roll_str = (
                    f"{roll_deg:.2f} deg" if isinstance(roll_deg, (int, float)) else str(roll_deg)
                )
                print(
                    f"  [{len(completed)}/{len(shard_cases)}] {res['scenario']}: {status} "
                    f"(pos={pos_str}, roll={roll_str}, t={res.get('wall_time_s', 0.0):.1f}s)",
                    flush=True,
                )

    ordered = [completed[c.name] for c in shard_cases if c.name in completed]
    report = summarize_results(
        ordered,
        suite=args.suite,
        shard=args.shard,
        physics_v2_preset=args.physics_v2_preset,
        gnc_v2_preset=args.gnc_v2_preset,
    )
    report["wall_time_total_s"] = perf_counter() - t0
    report["vehicle_preset"] = args.vehicle_preset
    if repo_ref_now:
        report["repo_ref"] = repo_ref_now
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DM100-3D] DONE {report['passed_cases']}/{report['total_cases']} "
        f"({100.0 * report['pass_rate']:.1f}%) -> {args.out_json}",
        flush=True,
    )
    if args.regression_baseline is not None:
        base_data = json.loads(args.regression_baseline.read_text(encoding="utf-8"))
        regs = check_regression_against_baseline(report, base_data)
        if regs:
            print(f"[DM100-3D] REGRESSION DETECTED: {regs}", file=sys.stderr, flush=True)
            raise SystemExit(2)
    if args.fail_on_failure and int(report["passed_cases"]) < int(report["total_cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
