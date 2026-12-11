"""DM100-R v8.0 Zero-Cost Cloud Custom-Environment 6DOF Simulator API (`cloud_sim.app`).

Designed for free-tier Hugging Face Spaces (Docker, port 7860) and Google Cloud Run
(`PORT` env var). Runs the real native C++20 `_dm100_cpp` + MuJoCo 6DOF DM100-R v7.0
simulation (< 1.5 s per full launch-to-touchdown Earth flight) with user-selected wind,
sea state, pad slope, GPS blackout, and engine-out parameters, returning a live replay
object directly playable by the Three.js Web 3D Explorer (`docs/web/`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dm100_3d._backend import active_backend_name, get_cpp_backend
from dm100_3d.config import (
    DM100R_V60_ASDS_ANCHOR_XY_M,
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.physics import Atmosphere3DSettings, Wind3DConfig
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "docs" / "web"

_EXECUTOR = ThreadPoolExecutor(max_workers=int(os.environ.get("DM100_CLOUD_WORKERS", "2")))
_MAX_SIM_WALL_S = float(os.environ.get("DM100_MAX_SIM_WALL_S", "45.0"))


class CustomSimRequest(BaseModel):
    """User-configurable physical environment envelope (strictly bounded for safety)."""

    mode: Literal["rtls", "asds", "polar_sso", "engine_out"] = "rtls"
    wind_ground_m_s: float = Field(default=3.0, ge=-12.0, le=12.0)
    wind_aloft_m_s: float = Field(default=12.0, ge=-35.0, le=35.0)
    wind_azimuth_deg: float = Field(default=45.0, ge=0.0, le=360.0)
    sea_state: int = Field(default=3, ge=0, le=5)
    pad_slope_deg: float = Field(default=0.0, ge=0.0, le=3.0)
    gps_blackout_s: float = Field(default=0.0, ge=0.0, le=45.0)
    dryden_sigma_m_s: float = Field(default=1.2, ge=0.0, le=3.5)
    engine_out_index: int | None = Field(default=None, ge=1, le=6)
    engine_out_time_s: float = Field(default=75.0, ge=35.0, le=125.0)
    seed: int = Field(default=80001, ge=1, le=2_000_000_000)


def _build_wind_config(req: CustomSimRequest) -> Wind3DConfig:
    az = math.radians(float(req.wind_azimuth_deg))
    ca, sa = math.cos(az), math.sin(az)
    gx, gy = float(req.wind_ground_m_s) * ca, float(req.wind_ground_m_s) * sa
    ax, ay = float(req.wind_aloft_m_s) * ca, float(req.wind_aloft_m_s) * sa
    wx = ((0.0, gx), (50.0, gx), (10_500.0, ax), (100_000.0, ax))
    wy = ((0.0, gy), (50.0, gy), (10_500.0, ay), (100_000.0, ay))
    return Wind3DConfig(
        wind_x_profile=wx,
        wind_y_profile=wy,
        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
        forecast_wind_x_profile=wx,
        forecast_wind_y_profile=wy,
    )


def _pack_web_replay_frames(
    frames: list[Any],
    *,
    max_points: int = 560,
    eo_engine_idx: int | None = None,
) -> list[dict[str, Any]]:
    """Adaptive keyframe encoder matching Web 3D Explorer v8.0 schema (with v7.0 channels)."""
    n = len(frames)
    if n == 0:
        return []
    keep: set[int] = {0, n - 1}
    must: set[int] = {0, n - 1}
    t_end = float(frames[-1].time_s)
    sep_t: float | None = None
    for fr in frames:
        if not bool(fr.upper_attached):
            sep_t = float(fr.time_s)
            break

    bg_stride = max(1, n // 150)
    for i in range(0, n, bg_stride):
        keep.add(i)
    for i in range(1, n):
        if (
            str(frames[i].phase) != str(frames[i - 1].phase)
            or bool(frames[i].upper_attached) != bool(frames[i - 1].upper_attached)
            or int(getattr(frames[i], "active_engines", 0))
            != int(getattr(frames[i - 1], "active_engines", 0))
        ):
            keep.update((i - 1, i))
            must.update((i - 1, i))

    for i, fr in enumerate(frames):
        t = float(fr.time_s)
        ph = str(fr.phase).lower()
        if (
            (t <= 10.0 and i % 10 == 0)
            or (sep_t is not None and (sep_t - 2.0 <= t <= sep_t + 22.0) and i % 8 == 0)
            or (ph in {"entry_burn", "aero_glide"} and i % 12 == 0)
            or (t >= t_end - 22.0 and i % 6 == 0)
        ):
            keep.add(i)

    ordered = sorted(keep)
    if len(ordered) > max_points:
        step = len(ordered) / max_points
        ordered = sorted({ordered[int(k * step)] for k in range(max_points)} | must)

    out: list[dict[str, Any]] = []
    for i in ordered:
        fr = frames[i]
        p = fr.base_pos_enu_m if getattr(fr, "base_pos_enu_m", None) is not None else fr.pos_enu_m
        v = fr.vel_enu_m_s
        q = fr.quat_wxyz
        spd = math.hypot(math.hypot(float(v[0]), float(v[1])), float(v[2]))
        e7_vals = getattr(fr, "engine_throttles_7", None)
        e7_mask = 0
        if e7_vals is not None and len(e7_vals) >= 7:
            for e_i in range(7):
                if float(e7_vals[e_i]) > 0.015:
                    e7_mask |= 1 << e_i
            eng_cnt = bin(e7_mask).count("1")
        else:
            eng_cnt = int(getattr(fr, "active_engines", 0))
            if eng_cnt >= 7:
                e7_mask = 0b1111111
            elif eng_cnt >= 3:
                e7_mask = 0b0010011
            elif eng_cnt >= 1:
                e7_mask = 0b0000001

        item: dict[str, Any] = {
            "t": round(float(fr.time_s), 2),
            "p": [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)],
            "v": [round(float(v[0]), 2), round(float(v[1]), 2), round(float(v[2]), 2)],
            "q": [round(float(q[k]), 4) for k in range(4)],
            "spd": round(spd, 1),
            "thr": round(float(fr.throttle), 3),
            "eng": eng_cnt,
            "e7": e7_mask,
            "prop": round(float(fr.main_propellant_kg), 1),
            "rcs": round(float(getattr(fr, "rcs_propellant_kg", 0.0)), 1),
            "gear": round(float(fr.gear_extension), 2),
            "fin": round(float(fr.fin_extension), 2),
            "up": int(bool(fr.upper_attached)),
            "ph": str(fr.phase),
            "aoa": round(float(getattr(fr, "alpha_deg", 0.0)), 1),
            "m": round(float(getattr(fr, "mach", 0.0)), 2),
            "qd": round(float(getattr(fr, "dynamic_pressure_pa", 0.0)) / 1000.0, 2),
            "tps": round(float(getattr(fr, "tps_temp_k", 288.15) or 288.15), 1),
        }
        gim = getattr(fr, "gimbal_rad", None)
        if gim is not None and len(gim) >= 2:
            item["gim"] = [round(float(gim[0]), 4), round(float(gim[1]), 4)]
        rcs_t = getattr(fr, "rcs_torque_body_nm", None)
        if rcs_t is not None and len(rcs_t) >= 3 and max(abs(float(x)) for x in rcs_t[:3]) > 50.0:
            item["rcst"] = [round(float(rcs_t[k]), 0) for k in range(3)]
        fin_def = getattr(fr, "fin_deflection_rad", None)
        if float(fr.fin_extension) > 0.05 and fin_def is not None:
            item["fin_def"] = [round(float(d), 3) for d in fin_def[:4]]
        if eo_engine_idx is not None and str(getattr(fr, "fdir_state", "NOMINAL")) != "NOMINAL":
            item["ef"] = 1 << int(eo_engine_idx)
            item["fdir"] = f"EO-{int(eo_engine_idx)}"
        if bool(getattr(fr, "octagrabber_engaged", False)):
            item["og"] = 1
        up_p = getattr(fr, "upper_pos_enu_m", None)
        up_q = getattr(fr, "upper_quat_wxyz", None)
        if (not bool(fr.upper_attached)) and up_p is not None and up_q is not None:
            item["up_p"] = [round(float(up_p[k]), 2) for k in range(3)]
            item["up_q"] = [round(float(up_q[k]), 4) for k in range(4)]
        dp = getattr(fr, "deck_pos_enu_m", None)
        if dp is not None:
            item["dp"] = [round(float(dp[k]), 2) for k in range(3)]
            dq = getattr(fr, "deck_quat_wxyz", None)
            if dq is not None:
                item["dq"] = [round(float(dq[k]), 4) for k in range(4)]
        out.append(item)
    return out


def run_custom_simulation_sync(req: CustomSimRequest) -> dict[str, Any]:
    """Execute one custom DM100-R v7.0 6DOF simulation and return a Web 3D replay dict."""
    t0 = time.perf_counter()
    wind = _build_wind_config(req)
    eo_idx: int | None = None

    if req.mode == "asds":
        veh = DM100VehicleConfig.dm100_r_asds_v70()
        pv2 = PhysicsV2Config.dm100r_asds_wet_v70(
            sea_state=int(req.sea_state),
            wave_seed=int(req.seed),
            dryden_sigma_m_s=float(req.dryden_sigma_m_s),
            gps_blackout_duration_s=float(req.gps_blackout_s),
        )
        gv2 = GncV2Config.dm100r_asds_wet_v70()
        env_name = "asds_ocean"
        target_xy = [float(DM100R_V60_ASDS_ANCHOR_XY_M[0]), float(DM100R_V60_ASDS_ANCHOR_XY_M[1])]
    else:
        veh = DM100VehicleConfig.dm100_r_v70()
        overrides: dict[str, Any] = {
            "dryden_sigma_m_s": float(req.dryden_sigma_m_s),
            "pad_slope_deg": float(req.pad_slope_deg),
            "gps_blackout_duration_s": float(req.gps_blackout_s),
        }
        if req.mode == "polar_sso":
            overrides["launch_azimuth_deg"] = 202.0
        if req.mode == "engine_out" or req.engine_out_index is not None:
            eo_idx = int(req.engine_out_index or 5)
            overrides["engine_out_index"] = eo_idx
            overrides["engine_out_time_s"] = float(req.engine_out_time_s)
            overrides["engine_out_spindown_tau_s"] = 0.25
        pv2 = PhysicsV2Config.dm100r_v70(**overrides)
        gv2 = (
            dataclasses.replace(GncV2Config.dm100r_v70(), launch_azimuth_deg=202.0)
            if req.mode == "polar_sso"
            else GncV2Config.dm100r_v70()
        )
        env_name = "earth_pad"
        target_xy = [0.0, 0.0]

    scen = Scenario3D(
        name=f"custom_{req.mode}_s{req.seed}",
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=wind,
        seed=int(req.seed),
        physics_v2=pv2,
        gnc_v2=gv2,
    )
    sim_cfg = SimConfig3D(
        record_replay=True,
        seed=int(req.seed),
        sensor_seed=int(req.seed) + 1000,
        physics_v2=pv2,
        gnc_v2=gv2,
    )
    res, frames = run_flight_3d(scen, vehicle=veh, sim_config=sim_cfg)
    wall_s = time.perf_counter() - t0

    v32m = res.get("v32_realism_metrics") or {}
    v70m = res.get("v70_physics_metrics") or {}
    s2 = res.get("upper_stage_orbit") or {}
    asds_m = res.get("asds_metrics") or {}
    if req.mode == "asds" and asds_m.get("anchor_xy_m"):
        target_xy = [float(asds_m["anchor_xy_m"][0]), float(asds_m["anchor_xy_m"][1])]

    summary: dict[str, Any] = {
        "passed": bool(res.get("requirements_passed", False)),
        "outcome": str(res.get("outcome", "unknown")),
        "fdir_state": str(res.get("fdir_state") or "NOMINAL"),
        "pos_err_m": round(float(res.get("position_error_m") or 0.0), 3),
        "vz_m_s": round(float(res.get("vertical_foot_speed_m_s") or 0.0), 3),
        "tilt_deg": round(float(res.get("tilt_deg") or 0.0), 3),
        "flight_time_s": round(float(res.get("flight_time_s") or 0.0), 1),
        "prop_rem_kg": round(float(res.get("main_remaining_kg") or 0.0), 1),
        "rcs_rem_kg": round(float(res.get("rcs_remaining_kg") or 0.0), 1),
        "peak_q_kpa": round(float(res.get("peak_dynamic_pressure_pa") or 0.0) / 1000.0, 2),
        "peak_tps_temp_k": round(float(v32m.get("peak_tps_temp_k") or 0.0), 1),
        "peak_ali_inner_wall_k": round(float(v70m.get("peak_ali_inner_wall_k") or 0.0), 1),
        "peak_pogo_g": round(float(v70m.get("peak_pogo_g") or 0.0), 3),
        "max_strut_binding_ratio": round(float(v70m.get("max_strut_binding_ratio") or 0.0), 3),
        "flight_fatigue_damage_d": round(float(v70m.get("flight_fatigue_damage_d") or 0.0), 5),
        "stage2_orbit_inserted": bool(s2.get("orbit_inserted", False)),
        "octagrabber_engaged": bool(asds_m.get("octagrabber_engaged", False)),
        "wall_time_s": round(wall_s, 2),
        "backend": active_backend_name(),
    }
    if eo_idx is not None:
        summary["eo_engine_idx"] = eo_idx

    return {
        "title": f"Custom DM100-R v7.0 ({req.mode.upper()})",
        "subtitle": (
            f"Wind {req.wind_ground_m_s:+.1f}/{req.wind_aloft_m_s:+.1f} m/s | "
            f"SS{req.sea_state} | Slope {req.pad_slope_deg:.1f} deg | "
            f"Blackout {req.gps_blackout_s:.0f} s | Seed {req.seed}"
        ),
        "environment": env_name,
        "target_xy": target_xy,
        "summary": summary,
        "frames": _pack_web_replay_frames(frames, eo_engine_idx=eo_idx),
    }


app = FastAPI(
    title="DM100-R v8.0 Cloud 6DOF Simulator",
    version="8.0.0",
    description="Zero-cost C++20 6DOF reusable launch vehicle custom environment simulator API.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    cpp = get_cpp_backend()
    return {
        "status": "ok",
        "version": "8.0.0",
        "backend": active_backend_name(),
        "fsw_abi": int(cpp.fsw_abi_version()) if cpp is not None else None,
    }


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    return {
        "bounds": {
            "wind_ground_m_s": [-12.0, 12.0],
            "wind_aloft_m_s": [-35.0, 35.0],
            "wind_azimuth_deg": [0.0, 360.0],
            "sea_state": [0, 5],
            "pad_slope_deg": [0.0, 3.0],
            "gps_blackout_s": [0.0, 45.0],
            "dryden_sigma_m_s": [0.0, 3.5],
        },
        "presets": {
            "rtls_nominal": CustomSimRequest(
                mode="rtls", wind_ground_m_s=3.0, wind_aloft_m_s=12.0
            ).model_dump(),
            "asds_ss4": CustomSimRequest(
                mode="asds", sea_state=4, wind_ground_m_s=6.0, wind_aloft_m_s=18.0
            ).model_dump(),
            "polar_sso": CustomSimRequest(
                mode="polar_sso", wind_ground_m_s=4.0, wind_aloft_m_s=16.0
            ).model_dump(),
            "engine_out_rtls": CustomSimRequest(
                mode="engine_out", engine_out_index=5, engine_out_time_s=75.0
            ).model_dump(),
        },
    }


@app.post("/api/simulate")
async def simulate(req: CustomSimRequest) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(_EXECUTOR, run_custom_simulation_sync, req),
            timeout=_MAX_SIM_WALL_S,
        )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Simulation exceeded wall-time guard.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {exc}") from exc


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
