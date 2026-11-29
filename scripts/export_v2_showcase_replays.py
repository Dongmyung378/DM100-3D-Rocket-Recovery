"""Export the 4 official DM100 3D v2.0.0 showcase 50 Hz replays (`.json.gz`) for UE 5.4 + HUD.

Designed to run on free Kaggle CPU (4 vCPU, 0 GPU quota) in ~4-5 minutes:
  1. dm100_v2_01_nominal_full             - Full v2 nominal RTLS + Stage 2 orbit
  2. dm100_v2_02_nightmare_blackout_slope - Dryden turbulence + 30 s GPS blackout + 2.5 deg pad
  3. dm100_v2_03_engine_out_recovery      - Ascent 1-engine EO (7->6 TVC trim) FDIR + RTLS landing
  4. dm100_v2_04_fin_jam_mpc_recovery     - Grid-fin jam (-8 deg AoA corridor) + 2 Hz GFOLD MPC
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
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

from dm100_3d.config import GncV2Config, PhysicsV2Config  # noqa: E402
from dm100_3d.gnc.mekf import SensorConfig3D  # noqa: E402
from dm100_3d.physics import Atmosphere3DSettings, Wind3DConfig  # noqa: E402
from dm100_3d.replay import export_replay_json  # noqa: E402
from dm100_3d.sim_3d import Disturbances3D, Scenario3D, SimConfig3D, run_flight_3d  # noqa: E402
from dm100_3d.validation_suites import build_edge_v2_suite  # noqa: E402


def build_v2_showcase_scenarios() -> list[tuple[str, Scenario3D]]:
    """Build the 4 CDR §5.4 showcase scenarios (+ backup for #2 if needed)."""
    edge_v2 = {s.name: s for s in build_edge_v2_suite()}
    base_v2 = PhysicsV2Config.full_v2()

    harsh_imu = SensorConfig3D(
        position_noise_m=1.0,
        velocity_noise_m_s=0.25,
        attitude_noise_deg=0.08,
        gyro_noise_deg_s=0.06,
        gyro_bias_deg_s=(0.03, -0.03, 0.03),
        dropout_rate=0.08,
        observation_delay_steps=1,
        action_delay_steps=1,
    )
    nom_imu = SensorConfig3D(
        position_noise_m=0.5,
        velocity_noise_m_s=0.15,
        attitude_noise_deg=0.05,
        gyro_noise_deg_s=0.05,
        gyro_bias_deg_s=(0.02, -0.02, 0.02),
        dropout_rate=0.05,
    )

    # 1. Nominal full v2 mission (all v2 physics + v2 GNC active, calm atmosphere)
    scen_01 = replace(
        edge_v2["edge3d-01-calm-nominal"],
        name="dm100_v2_01_nominal_full",
        physics_v2=base_v2,
        expected_mission_mode="RTLS",
    )

    # 2. Nightmare: severe Dryden turbulence + 30 s GPS blackout + 2.5 deg sloped pad
    wx_a = ((0.0, 4.0), (50.0, 4.0), (10_000.0, 10.0), (100_000.0, 10.0))
    wy_a = ((0.0, 5.0), (50.0, 5.0), (10_000.0, 12.0), (100_000.0, 12.0))
    scen_02 = Scenario3D(
        name="dm100_v2_02_nightmare_blackout_slope",
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_a,
            forecast_wind_y_profile=wy_a,
        ),
        disturbances=Disturbances3D(),
        sensors=harsh_imu,
        seed=504,
        physics_v2=replace(
            base_v2,
            dryden_sigma_m_s=2.0,
            gps_blackout_duration_s=30.0,
            pad_slope_deg=2.5,
            pad_slope_azimuth_deg=135.0,
        ),
        expected_mission_mode="RTLS",
    )
    scen_02_alt = Scenario3D(
        name="dm100_v2_02_nightmare_blackout_slope_alt",
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_a,
            forecast_wind_y_profile=wy_a,
        ),
        disturbances=Disturbances3D(),
        sensors=nom_imu,
        seed=505,
        physics_v2=replace(
            base_v2,
            dryden_sigma_m_s=1.6,
            gps_blackout_duration_s=30.0,
            pad_slope_deg=2.5,
            pad_slope_azimuth_deg=45.0,
        ),
        expected_mission_mode="RTLS",
    )

    # 3. Ascent 1-engine Engine-Out (7->6 TVC trim) FDIR + Stage 2 orbit + RTLS landing
    scen_03 = replace(
        edge_v2["edgev2-42-eo-ascent-late-rtls"],
        name="dm100_v2_03_engine_out_recovery",
    )

    # 4. Grid-fin jam (-8 deg during aero_glide) AoA corridor FDIR + 2 Hz online GFOLD MPC
    scen_04 = replace(
        edge_v2["edgev2-46-fin-jam-neg8-glide"],
        name="dm100_v2_04_fin_jam_mpc_recovery",
    )

    return [
        ("dm100_v2_01_nominal_full", scen_01),
        ("dm100_v2_02_nightmare_blackout_slope", scen_02),
        ("dm100_v2_03_engine_out_recovery", scen_03),
        ("dm100_v2_04_fin_jam_mpc_recovery", scen_04),
        ("dm100_v2_02_nightmare_blackout_slope_alt", scen_02_alt),
    ]


def _run_showcase_one(payload: tuple[str, Scenario3D, int, str]) -> dict[str, Any]:
    out_stem, scen, idx, out_dir_str = payload
    t0 = perf_counter()
    ss = np.random.SeedSequence([int(scen.seed), int(idx), 202605])
    sensor_seed = int(ss.generate_state(1, dtype=np.uint32)[0])
    pv2 = scen.physics_v2 or PhysicsV2Config.full_v2()
    summary, frames = run_flight_3d(
        scen,
        sim_config=SimConfig3D(
            record_replay=True,
            seed=scen.seed,
            sensor_seed=sensor_seed,
            physics_v2=pv2,
            gnc_v2=GncV2Config.full_v2(),
        ),
    )
    elapsed = perf_counter() - t0
    summary["wall_time_s"] = elapsed
    out_path = Path(out_dir_str) / f"{out_stem}_50hz.json.gz"
    export_replay_json(frames, out_path, metadata=summary)
    mpc_traj_frames = sum(1 for f in frames if f.mpc_predicted_traj_enu is not None)
    blackout_frames = sum(1 for f in frames if f.gps_blackout)
    summary["replay_gz_path"] = str(out_path)
    summary["replay_gz_bytes"] = out_path.stat().st_size
    summary["mpc_traj_frames"] = mpc_traj_frames
    summary["blackout_frames"] = blackout_frames
    print(
        f"[DONE] {out_stem}: pass={summary['requirements_passed']} outcome={summary['outcome']} "
        f"pos={summary.get('position_error_m')} m slope={summary.get('pad_slope_deg')} deg "
        f"frames={len(frames)} mpc_traj={mpc_traj_frames} bo_frames={blackout_frames} "
        f"size={out_path.stat().st_size / 1e6:.2f} MB ({elapsed:.1f} s)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 4 DM100 3D v2 showcase .json.gz replays.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/replays_v2"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-alt", action="store_true", default=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = build_v2_showcase_scenarios()
    if not args.include_alt:
        items = [it for it in items if not it[0].endswith("_alt")]

    tasks = [(stem, scen, idx, str(args.out_dir)) for idx, (stem, scen) in enumerate(items)]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_run_showcase_one, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: str(r["scenario"]))
    manifest_path = args.out_dir / "showcase_replays_manifest.json"
    manifest_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Wrote manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
