"""Build compact certified JSON bundle for the DM100 3D v4.1.1 Web 3D Replay & MC Explorer.

Generates `docs/web/data/showcase_bundle.json` directly from:
  1. Live certified 6DOF runs of all 4 mission architectures:
       - Earth RTLS (Full Realism Block 2 v4.1.1)
       - Wet ASDS Ocean Barge (Sea State 3 moving deck)
       - Track A: Mechazilla Chopstick Tower Catch (legless -830 kg)
       - Track B: Mars 0.38g Supersonic Retro-Propulsion (Mach 2.5 -> 0)
  2. Archived Kaggle CPU Monte Carlo datasets (`v3.0 mc-10000`, `v4.1.1 full_v32 mc-1000`,
     `v4.1.1 mc-asds-wet`, `v4.1.1 catch-mc-100`, `v4.0 mars-srp-100`).
  3. Real measured 50 Hz FSW WCET profile (`docs/results/v40_fsw_wcet_profile.json`).
"""

from __future__ import annotations

import gzip
import json
from math import hypot
from pathlib import Path
from typing import Any

from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.physics import MarsSrpScenario3D, run_mars_srp_3d
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d
from dm100_3d.validation_suites import get_validation_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "docs" / "results"
WEB_DATA_DIR = REPO_ROOT / "docs" / "web" / "data"


def _load_json_any(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _downsample_replay_frames(frames: list[Any], *, max_points: int = 620) -> list[dict[str, Any]]:
    """Adaptive sampling covering full flight, stage sep, entry/fins & terminal landing."""
    n = len(frames)
    if n == 0:
        return []
    keep_idx: set[int] = {0, n - 1}
    t_end = float(frames[-1].time_s)
    sep_t: float | None = None
    for fr in frames:
        if not bool(fr.upper_attached):
            sep_t = float(fr.time_s)
            break

    # 1. Guaranteed uniform full-flight backbone (~160 points) + exact phase boundaries
    bg_stride = max(1, n // 160)
    for i in range(0, n, bg_stride):
        keep_idx.add(i)
    for i in range(1, n):
        if str(frames[i].phase) != str(frames[i - 1].phase):
            keep_idx.add(i - 1)
            keep_idx.add(i)

    # 2. Dense keyframes at liftoff, stage separation, fin deploy / entry / glide, and terminal
    entry_indices: list[int] = []
    for i, fr in enumerate(frames):
        t = float(fr.time_s)
        ph = str(fr.phase).lower()
        fin_ext = float(fr.fin_extension)
        if (
            (t <= 12.0 and (i % 12 == 0))
            or (sep_t is not None and (sep_t - 2.0 <= t <= sep_t + 26.0) and (i % 8 == 0))
            or (t >= t_end - 22.0 and (i % 6 == 0))
        ):
            keep_idx.add(i)
        if ph in {"entry_burn", "aero_glide"} or (0.01 < fin_ext < 0.99):
            entry_indices.append(i)

    if entry_indices:
        entry_stride = max(1, len(entry_indices) // 110)
        for idx in entry_indices[::entry_stride]:
            keep_idx.add(idx)
        keep_idx.add(entry_indices[0])
        keep_idx.add(entry_indices[-1])

    ordered = sorted(keep_idx)
    if len(ordered) > max_points:
        step = len(ordered) / max_points
        ordered = sorted({ordered[int(k * step)] for k in range(max_points)} | {0, n - 1})

    out: list[dict[str, Any]] = []
    for i in ordered:
        fr = frames[i]
        # Export geometric hull base (station 0.0 m) so liftoff, touchdown, barge contact,
        # catch-pin height (23.2 m), and Stage 2 separation (24.0 m) never drift with CoM.
        p = fr.base_pos_enu_m if getattr(fr, "base_pos_enu_m", None) is not None else fr.pos_enu_m
        v = fr.vel_enu_m_s
        q = fr.quat_wxyz
        spd = hypot(hypot(float(v[0]), float(v[1])), float(v[2]))
        fin_ext = round(float(fr.fin_extension), 2)
        item: dict[str, Any] = {
            "t": round(float(fr.time_s), 2),
            "p": [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)],
            "v": [round(float(v[0]), 2), round(float(v[1]), 2), round(float(v[2]), 2)],
            "q": [
                round(float(q[0]), 4),
                round(float(q[1]), 4),
                round(float(q[2]), 4),
                round(float(q[3]), 4),
            ],
            "spd": round(spd, 1),
            "thr": round(float(fr.throttle), 3),
            "prop": round(float(fr.main_propellant_kg), 1),
            "gear": round(float(fr.gear_extension), 2),
            "fin": fin_ext,
            "up": int(bool(fr.upper_attached)),
            "ph": str(fr.phase),
        }
        fin_def = getattr(fr, "fin_deflection_rad", None)
        if fin_ext > 0.05 and fin_def is not None:
            defs = [round(float(d), 3) for d in fin_def[:4]]
            if any(abs(d) > 0.001 for d in defs):
                item["fin_def"] = defs
        up_p = getattr(fr, "upper_pos_enu_m", None)
        up_q = getattr(fr, "upper_quat_wxyz", None)
        if (not bool(fr.upper_attached)) and up_p is not None and up_q is not None:
            item["up_p"] = [
                round(float(up_p[0]), 2),
                round(float(up_p[1]), 2),
                round(float(up_p[2]), 2),
            ]
            item["up_q"] = [
                round(float(up_q[0]), 4),
                round(float(up_q[1]), 4),
                round(float(up_q[2]), 4),
                round(float(up_q[3]), 4),
            ]
        if getattr(fr, "deck_pos_enu_m", None) is not None:
            dp = fr.deck_pos_enu_m
            dq = fr.deck_quat_wxyz
            item["dp"] = [round(float(dp[0]), 2), round(float(dp[1]), 2), round(float(dp[2]), 2)]
            if dq is not None:
                item["dq"] = [
                    round(float(dq[0]), 4),
                    round(float(dq[1]), 4),
                    round(float(dq[2]), 4),
                    round(float(dq[3]), 4),
                ]
        out.append(item)
    return out


def _downsample_mars_trace(
    trace: list[list[float]],
    *,
    init_prop_kg: float = 14_500.0,
    final_prop_kg: float | None = None,
    max_points: int = 380,
) -> list[dict[str, Any]]:
    n = len(trace)
    if n == 0:
        return []
    phase_names = {0: "SupersonicEntry", 1: "SRP3Engine", 2: "SubsonicTerminal"}

    # Reconstruct propellant time series from trace normalized throttle [row[11]]
    # (3 x 220 kN Mars cluster, Isp = 352 s, calibrated to certified final_prop_kg)
    full_max_thrust_n = 3.0 * 220_000.0
    mdot_full = full_max_thrust_n / (352.0 * 9.80665)
    raw_burn: list[float] = [0.0]
    for i in range(1, n):
        dt_s = max(0.0, float(trace[i][0]) - float(trace[i - 1][0]))
        thr_mid = 0.5 * (
            max(0.0, min(1.0, float(trace[i - 1][11]))) + max(0.0, min(1.0, float(trace[i][11])))
        )
        raw_burn.append(raw_burn[-1] + mdot_full * thr_mid * dt_s)
    total_raw_burn = raw_burn[-1]
    if final_prop_kg is not None and total_raw_burn > 1e-6:
        burn_scale = max(0.0, init_prop_kg - final_prop_kg) / total_raw_burn
    else:
        burn_scale = 1.0
    prop_series = [max(0.0, init_prop_kg - b * burn_scale) for b in raw_burn]

    t_end = float(trace[-1][0])
    keep: set[int] = {0, n - 1}
    for i, row in enumerate(trace):
        if row[0] >= t_end - 22.0 and (i % 3 == 0):
            keep.add(i)
    stride = max(1, n // max(1, max_points - len(keep)))
    for i in range(0, n, stride):
        keep.add(i)
    out: list[dict[str, Any]] = []
    # Mars RK4 uses foot_offset_m = 9.5 m from CoM to landing feet; 3D mesh feet sit at y = -1.0 m
    # relative to hull base (station 0.0 m), so shift along body -Z by 8.5 m.
    com_to_base_m = 8.5
    for i in sorted(keep):
        row = trace[i]
        # Actual 15-col schema from v40_nextgen:
        # [t, x, y, z, vx, vy, vz, qw, qx, qy, qz, norm_throttle, mach, tps_temp_k, phase_id]
        t_s = float(row[0])
        px, py, pz = float(row[1]), float(row[2]), float(row[3])
        vx, vy, vz = float(row[4]), float(row[5]), float(row[6])
        qw, qx, qy, qz = float(row[7]), float(row[8]), float(row[9]), float(row[10])
        # Body +Z axis in ENU from unit quaternion (qw, qx, qy, qz)
        r02 = 2.0 * (qx * qz + qw * qy)
        r12 = 2.0 * (qy * qz - qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        bx = px - com_to_base_m * r02
        by = py - com_to_base_m * r12
        bz = max(0.0, pz - com_to_base_m * r22)
        thr_norm = max(0.0, min(1.0, float(row[11])))
        mach = max(0.0, float(row[12]))
        tps_k = float(row[13])
        ph_id = int(round(float(row[14])))
        h_foot = max(0.0, pz - 9.5)
        gear_ext = max(0.0, min(1.0, (160.0 - h_foot) / 40.0))
        out.append(
            {
                "t": round(t_s, 2),
                "p": [round(bx, 2), round(by, 2), round(bz, 2)],
                "v": [round(vx, 2), round(vy, 2), round(vz, 2)],
                "q": [round(qw, 4), round(qx, 4), round(qy, 4), round(qz, 4)],
                "spd": round(hypot(hypot(vx, vy), vz), 1),
                "mach": round(mach, 2),
                "tps": round(tps_k, 1),
                "thr": round(thr_norm, 3),
                "prop": round(prop_series[i], 1),
                "gear": round(gear_ext, 2),
                "fin": 0.0,
                "up": 0,
                "ph": phase_names.get(ph_id, "MarsEDL"),
            }
        )
    return out


def _extract_mc_cloud(
    data: dict[str, Any] | None, *, label: str, max_points: int = 10_000
) -> dict[str, Any] | None:
    if data is None:
        return None
    results = data.get("results", [])
    if not results:
        return None
    n_total = len(results)
    n_pass = sum(1 for r in results if r.get("requirements_passed"))
    n_cat = sum(1 for r in results if r.get("catastrophic_failure"))

    xs: list[float] = []
    ys: list[float] = []
    pos_errs: list[float] = []
    vzs: list[float] = []
    tilts: list[float] = []
    props_rem: list[float] = []
    passed_flags: list[int] = []

    stride = max(1, n_total // max_points)
    for r in results[::stride]:
        pe = r.get("position_error_m")
        vz = r.get("vertical_foot_speed_m_s")
        tl = r.get("tilt_deg")
        pr = r.get("main_remaining_kg")
        xy = r.get("pos_xy_m") or r.get("final_pos_enu_m")
        if pe is None or vz is None:
            continue
        if isinstance(xy, list) and len(xy) >= 2:
            x_v, y_v = float(xy[0]), float(xy[1])
            # For ASDS flights anchored around (358000, -5600), store pad-relative offset if huge
            if abs(x_v) > 5_000.0:
                anchor = (r.get("asds_metrics") or {}).get("anchor_xy_m") or [358_000.0, -5_600.0]
                x_v -= float(anchor[0])
                y_v -= float(anchor[1])
        else:
            # Deterministic spiral projection when only scalar pos_err stored
            idx = len(xs)
            ang = idx * 2.3999632297
            import math

            x_v = float(pe) * math.cos(ang)
            y_v = float(pe) * math.sin(ang)
        xs.append(round(x_v, 3))
        ys.append(round(y_v, 3))
        pos_errs.append(round(float(pe), 3))
        vzs.append(round(float(vz), 3))
        tilts.append(round(float(tl or 0.0), 3))
        props_rem.append(round(float(pr or 0.0), 1))
        passed_flags.append(1 if r.get("requirements_passed") else 0)

    return {
        "label": label,
        "suite": str(data.get("suite", label)),
        "total": n_total,
        "passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(n_total, 1), 2),
        "catastrophic": n_cat,
        "x_m": xs,
        "y_m": ys,
        "pos_err_m": pos_errs,
        "vz_m_s": vzs,
        "tilt_deg": tilts,
        "prop_rem_kg": props_rem,
        "ok": passed_flags,
    }


def main() -> None:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[Web Data] Generating 4 live certified 6DOF mission replays...", flush=True)

    # 1. Earth RTLS (Full v3.2 Realism)
    rtls_scen = Scenario3D(name="web-rtls-v32", seed=4001)
    rtls_sum, rtls_frames = run_flight_3d(
        rtls_scen,
        vehicle=DM100VehicleConfig.block2(),
        sim_config=SimConfig3D(
            seed=4001,
            sensor_seed=5001,
            record_replay=True,
            physics_v2=PhysicsV2Config.full_v32(),
            gnc_v2=GncV2Config.full_v32(),
        ),
    )

    # 2. Wet ASDS Ocean Barge (Sea State 3)
    asds_scen = get_validation_suite("mc-asds-wet")[0]
    asds_sum, asds_frames = run_flight_3d(
        asds_scen,
        vehicle=DM100VehicleConfig.block2(),
        sim_config=SimConfig3D(
            seed=asds_scen.seed,
            sensor_seed=asds_scen.seed + 1000,
            record_replay=True,
            physics_v2=asds_scen.physics_v2 or PhysicsV2Config.asds_wet_v31(),
            gnc_v2=GncV2Config.asds_wet_v31(),
        ),
    )

    # 3. Track A: Mechazilla Chopstick Tower Catch (legless -830 kg)
    catch_scen = get_validation_suite("catch-mc-100")[0]
    catch_sum, catch_frames = run_flight_3d(
        catch_scen,
        vehicle=DM100VehicleConfig.chopstick_block2(),
        sim_config=SimConfig3D(
            seed=catch_scen.seed,
            sensor_seed=catch_scen.seed + 1000,
            record_replay=True,
            physics_v2=PhysicsV2Config.chopstick_v40(),
            gnc_v2=GncV2Config.chopstick_v40(),
        ),
    )

    # 4. Track B: Mars 0.38g Supersonic Retro-Propulsion (Mach 2.54 -> 0)
    mars_scen = MarsSrpScenario3D(name="web-mars-srp-v40", seed=4001)
    mars_sum, mars_trace = run_mars_srp_3d(mars_scen, record_trace=True)

    replays = {
        "rtls_v32": {
            "title": "Earth RTLS — Full v3.2 Realism (LZ-1)",
            "subtitle": "Block 2 + Hold-Down + POGO + TPS + Ullage + Causal Sensor FDIR",
            "environment": "earth_pad",
            "target_xy": [0.0, 0.0],
            "summary": {
                "passed": bool(rtls_sum["requirements_passed"]),
                "outcome": rtls_sum["outcome"],
                "pos_err_m": round(float(rtls_sum.get("position_error_m") or 0.0), 3),
                "vz_m_s": round(float(rtls_sum.get("vertical_foot_speed_m_s") or 0.0), 3),
                "tilt_deg": round(float(rtls_sum.get("tilt_deg") or 0.0), 3),
                "flight_time_s": round(float(rtls_sum["flight_time_s"]), 1),
                "prop_rem_kg": round(float(rtls_sum.get("main_remaining_kg") or 0.0), 1),
            },
            "frames": _downsample_replay_frames(rtls_frames),
        },
        "asds_wet": {
            "title": "Wet ASDS Ocean Barge — Sea State 3 (358 km Downrange)",
            "subtitle": "6DOF JONSWAP Waves + DP Drift + Hydraulic Lockout + Wave-Sync MPC",
            "environment": "asds_ocean",
            "target_xy": list(
                (asds_sum.get("asds_metrics") or {}).get("anchor_xy_m") or [358_000.0, -5_600.0]
            ),
            "summary": {
                "passed": bool(asds_sum["requirements_passed"]),
                "outcome": asds_sum["outcome"],
                "pos_err_m": round(float(asds_sum.get("position_error_m") or 0.0), 3),
                "vz_m_s": round(float(asds_sum.get("vertical_foot_speed_m_s") or 0.0), 3),
                "tilt_deg": round(float(asds_sum.get("tilt_deg") or 0.0), 3),
                "flight_time_s": round(float(asds_sum["flight_time_s"]), 1),
                "prop_rem_kg": round(float(asds_sum.get("main_remaining_kg") or 0.0), 1),
            },
            "frames": _downsample_replay_frames(asds_frames),
        },
        "chopstick_catch": {
            "title": "Track A: Mechazilla Chopstick Tower Catch (Legless -830 kg)",
            "subtitle": "32 m Rail Mid-Air Capture + Compliant Twin-Pin Hydraulic Damper Arms",
            "environment": "chopstick_tower",
            "target_xy": [0.0, 0.0],
            "rail_height_m": 32.0,
            "summary": {
                "passed": bool(catch_sum["requirements_passed"]),
                "outcome": catch_sum["outcome"],
                "pos_err_m": round(
                    float(
                        (catch_sum.get("v40_chopstick_metrics") or {}).get("contact_pos_err_m")
                        or 0.0
                    ),
                    3,
                ),
                "vz_m_s": round(
                    float(
                        (catch_sum.get("v40_chopstick_metrics") or {}).get("contact_vz_m_s") or 0.0
                    ),
                    3,
                ),
                "tilt_deg": round(
                    float(
                        (catch_sum.get("v40_chopstick_metrics") or {}).get("contact_tilt_deg")
                        or 0.0
                    ),
                    3,
                ),
                "flight_time_s": round(float(catch_sum["flight_time_s"]), 1),
                "prop_rem_kg": round(float(catch_sum.get("main_remaining_kg") or 0.0), 1),
                "arm_stroke_m": round(
                    float(
                        (catch_sum.get("v40_chopstick_metrics") or {}).get("max_arm_stroke_m")
                        or 0.0
                    ),
                    3,
                ),
                "pin_load_kn": round(
                    float(
                        (catch_sum.get("v40_chopstick_metrics") or {}).get("max_pin_load_n") or 0.0
                    )
                    / 1000.0,
                    1,
                ),
            },
            "frames": _downsample_replay_frames(catch_frames),
        },
        "mars_srp": {
            "title": "Track B: Mars 0.38g Supersonic Retro-Propulsion (Jezero EDL)",
            "subtitle": "Mach 2.54 -> 0 CO2 Atmosphere + Dust Storm Wind + Bow-Shock SRP Drag",
            "environment": "mars_crater",
            "target_xy": [0.0, 0.0],
            "summary": {
                "passed": bool(mars_sum["requirements_passed"]),
                "outcome": mars_sum["outcome"],
                "pos_err_m": round(float(mars_sum["position_error_m"]), 3),
                "vz_m_s": round(float(mars_sum["vertical_foot_speed_m_s"]), 3),
                "tilt_deg": round(float(mars_sum["tilt_deg"]), 3),
                "flight_time_s": round(float(mars_sum["flight_time_s"]), 1),
                "prop_rem_kg": round(float(mars_sum["main_remaining_kg"]), 1),
                "srp_ignition_mach": round(float(mars_sum["srp_ignition_mach"]), 2),
                "peak_tps_temp_k": round(float(mars_sum["peak_tps_temp_k"]), 1),
            },
            "frames": _downsample_mars_trace(
                mars_trace,
                init_prop_kg=float(mars_scen.init_propellant_kg),
                final_prop_kg=float(mars_sum["main_remaining_kg"]),
            ),
        },
    }

    # Load certified MC dispersion clouds from docs/results
    mc_sources = [
        (
            "mc_10000",
            "v3.0 RTLS 10,000-Flight MC",
            RESULTS_DIR / "validation_3d_v30_mc10000.json.gz",
        ),
        (
            "v32_mc1000",
            "v4.1.1 Full Realism 1,000 MC",
            RESULTS_DIR / "validation_3d_v32_mc1000.json.gz",
        ),
        (
            "asds_wet_500",
            "v4.1.1 Wet ASDS 500 MC",
            RESULTS_DIR / "validation_3d_v31_mc_asds_wet.json.gz",
        ),
        (
            "catch_mc100",
            "v4.1.1 Chopstick Catch 100 MC",
            RESULTS_DIR / "validation_3d_v40_catch_mc100.json",
        ),
        (
            "mars_srp100",
            "v4.0 Mars 0.38g SRP 100 MC",
            RESULTS_DIR / "validation_3d_v40_mars_srp_100.json",
        ),
    ]
    mc_clouds: dict[str, Any] = {}
    for key, label, path in mc_sources:
        cloud = _extract_mc_cloud(_load_json_any(path), label=label)
        if cloud is not None:
            mc_clouds[key] = cloud

    wcet_data = _load_json_any(RESULTS_DIR / "v40_fsw_wcet_profile.json") or {}

    bundle = {
        "version": "4.1.1",
        "fsw_abi_version": 400,
        "replays": replays,
        "mc_clouds": mc_clouds,
        "wcet": wcet_data,
    }
    out_path = WEB_DATA_DIR / "showcase_bundle.json"
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[Web Data] Wrote {out_path} ({size_kb:.1f} KB) with "
        f"{len(replays)} replays & {len(mc_clouds)} MC clouds."
    )


if __name__ == "__main__":
    main()
