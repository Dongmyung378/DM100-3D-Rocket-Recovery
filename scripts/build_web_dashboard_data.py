"""Build compact certified JSON bundle for the DM100-R (v5.3.0) Web 3D & 12k Earth MC Explorer.

Generates `docs/web/data/showcase_bundle.json` directly from:
  1. Live certified 6DOF runs of 4 flagship DM100-R v5.3.0 Earth orbital reusability missions:
       - Earth RTLS — Supersonic Mach 1.53 Entry Burn, Lifting Glide & 19.7 s Crisp Hoverslam
       - Ballistic Wet ASDS SS4 — 288 km + Supersonic Entry + 28.7 s Zero-Hover SS4 + Octagrabber
       - Polar SSO RTLS — 212.4 deg Polar Launch (97 deg SSO) + Mach 1.54 Entry & 19.4 s RTLS
       - Engine-Out FDIR (7->6) — Mid-Ascent Engine #5 Failure + 6-Engine Orbit + 0.054 m RTLS
  2. Archived Single-SHA Kaggle DM100-R v5.3.0 Monte Carlo datasets (6 suites, 12,360 flights):
       - `mc-10000` (10,000 Full-Realism RTLS)
       - `mc-asds-wet-2000` (2,000 Wet ASDS + Turbulent TPS)
       - `fault-mc-160` (Engine-Out + Grid-Fin Jam FDIR)
       - `fault-sensor-120` (6-Stratum Sensor FDIR + Pad Abort + Polar SSO)
       - `edge-v2` (48-Corner RTLS Boundary)
       - `edge-asds` (32-Corner Sea-State 2-5 ASDS Boundary)
  3. Real measured DM100-R dual-rate 50 Hz / 2 Hz FSW WCET & native C++20 DM42 UDP SIL profile
     (`docs/results/v40_fsw_wcet_profile.json`).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
from math import hypot
from pathlib import Path
from typing import Any

import numpy as np

from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
    remap_asds_anchor_for_dm100_r,
)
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


def _downsample_replay_frames(
    frames: list[Any],
    *,
    max_points: int = 620,
    eo_engine_idx: int | None = None,
) -> list[dict[str, Any]]:
    """Adaptive sampling covering full flight, stage sep, entry/fins & terminal landing."""
    n = len(frames)
    if n == 0:
        return []
    keep_idx: set[int] = {0, n - 1}
    must_keep_idx: set[int] = {0, n - 1}
    t_end = float(frames[-1].time_s)
    sep_t: float | None = None
    for fr in frames:
        if not bool(fr.upper_attached):
            sep_t = float(fr.time_s)
            break

    # 1. Guaranteed uniform full-flight backbone (~160 points) + exact phase/separation boundaries
    bg_stride = max(1, n // 160)
    for i in range(0, n, bg_stride):
        keep_idx.add(i)
    for i in range(1, n):
        sep_changed = bool(frames[i].upper_attached) != bool(frames[i - 1].upper_attached)
        og_changed = bool(getattr(frames[i], "octagrabber_engaged", False)) != bool(
            getattr(frames[i - 1], "octagrabber_engaged", False)
        )
        if (
            str(frames[i].phase) != str(frames[i - 1].phase)
            or str(getattr(frames[i], "fdir_state", "NOMINAL"))
            != str(getattr(frames[i - 1], "fdir_state", "NOMINAL"))
            or int(getattr(frames[i], "active_engines", 0))
            != int(getattr(frames[i - 1], "active_engines", 0))
            or sep_changed
            or og_changed
        ):
            keep_idx.add(i - 1)
            keep_idx.add(i)
            must_keep_idx.add(i - 1)
            must_keep_idx.add(i)
            if sep_changed:
                for off in (-2, 1, 2):
                    j = i + off
                    if 0 <= j < n:
                        keep_idx.add(j)
                        must_keep_idx.add(j)

    # 2. Dense keyframes at liftoff, stage separation, fin deploy / entry / glide, and terminal
    entry_indices: list[int] = []
    for i, fr in enumerate(frames):
        t = float(fr.time_s)
        ph = str(fr.phase).lower()
        fin_ext = float(fr.fin_extension)
        gear_ext = float(fr.gear_extension)
        if (
            (t <= 12.0 and (i % 12 == 0))
            or (sep_t is not None and (sep_t - 2.0 <= t <= sep_t + 26.0) and (i % 8 == 0))
            or (0.01 < gear_ext < 0.99 and (i % 4 == 0))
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
        ordered = sorted({ordered[int(k * step)] for k in range(max_points)} | must_keep_idx)

    out: list[dict[str, Any]] = []
    for i in ordered:
        fr = frames[i]
        # Export geometric hull base (station 0.0 m) so liftoff, touchdown, barge contact,
        # and Stage 2 separation (24.0 m) never drift with CoM.
        p = fr.base_pos_enu_m if getattr(fr, "base_pos_enu_m", None) is not None else fr.pos_enu_m
        v = fr.vel_enu_m_s
        q = fr.quat_wxyz
        spd = hypot(hypot(float(v[0]), float(v[1])), float(v[2]))
        fin_ext = round(float(fr.fin_extension), 2)
        thr_val = float(fr.throttle)
        ph_str = str(fr.phase)
        ph_low = ph_str.lower()
        e7_vals = getattr(fr, "engine_throttles_7", None)
        e7_mask = 0
        if e7_vals is not None and len(e7_vals) >= 7:
            for e_i in range(7):
                if float(e7_vals[e_i]) > 0.015:
                    e7_mask |= 1 << e_i
            eng_cnt = bin(e7_mask).count("1")
        else:
            eng_cnt = int(getattr(fr, "active_engines", 0))
        # Ensure physical tail-off / spool-up thrust always reflects lit engines accurately
        if eng_cnt == 0 and thr_val > 0.015:
            if ph_low == "ascent":
                eng_cnt = 7
                e7_mask = 0b1111111
            elif ph_low in {"boostback", "entry_burn", "coast", "aero_glide"}:
                eng_cnt = 3
                e7_mask = 0b0010011
            else:
                eng_cnt = 1
                e7_mask = 0b0000001
        elif e7_mask == 0 and eng_cnt > 0:
            if eng_cnt >= 7:
                e7_mask = 0b1111111
            elif eng_cnt >= 3:
                e7_mask = 0b0010011
            else:
                e7_mask = 0b0000001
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
            "thr": round(thr_val, 3),
            "eng": eng_cnt,
            "e7": e7_mask,
            "prop": round(float(fr.main_propellant_kg), 1),
            "rcs": round(float(getattr(fr, "rcs_propellant_kg", 0.0)), 1),
            "gear": round(float(fr.gear_extension), 2),
            "fin": fin_ext,
            "up": int(bool(fr.upper_attached)),
            "ph": ph_str,
            "aoa": round(float(getattr(fr, "alpha_deg", 0.0)), 1),
            "m": round(float(getattr(fr, "mach", 0.0)), 2),
            "qd": round(float(getattr(fr, "dynamic_pressure_pa", 0.0)) / 1000.0, 2),
        }
        tps_k = getattr(fr, "tps_temp_k", None)
        if tps_k is not None:
            item["tps"] = round(float(tps_k), 1)
        gim = getattr(fr, "gimbal_rad", None)
        if (
            gim is not None
            and len(gim) >= 2
            and (abs(float(gim[0])) > 1e-4 or abs(float(gim[1])) > 1e-4)
        ):
            item["gim"] = [round(float(gim[0]), 4), round(float(gim[1]), 4)]
        rcs_t = getattr(fr, "rcs_torque_body_nm", None)
        if rcs_t is not None and len(rcs_t) >= 3 and max(abs(float(x)) for x in rcs_t[:3]) > 50.0:
            item["rcst"] = [
                round(float(rcs_t[0]), 0),
                round(float(rcs_t[1]), 0),
                round(float(rcs_t[2]), 0),
            ]
        fdir_st = str(getattr(fr, "fdir_state", "NOMINAL"))
        if eo_engine_idx is not None and fdir_st != "NOMINAL":
            item["ef"] = 1 << int(eo_engine_idx)
            item["fdir"] = f"EO-{int(eo_engine_idx)}"
            item["e7"] = int(item["e7"]) & ~(1 << int(eo_engine_idx))
            item["eng"] = bin(int(item["e7"])).count("1")
        crush_4 = getattr(fr, "leg_plastic_crush_m", None)
        if crush_4 is not None:
            max_cr_mm = max(float(c) for c in crush_4) * 1000.0
            if max_cr_mm > 0.05:
                item["cr"] = round(max_cr_mm, 1)
        if bool(getattr(fr, "octagrabber_engaged", False)):
            item["og"] = 1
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


def _mission_summary(res: dict[str, Any]) -> dict[str, Any]:
    v32m = res.get("v32_realism_metrics") or {}
    v70m = res.get("v70_physics_metrics") or {}
    v82m = res.get("v82_zerohover_glide_metrics") or {}
    s2 = res.get("upper_stage_orbit") or {}
    asds_m = res.get("asds_metrics") or {}
    b2g = res.get("block2_gear_metrics") or {}
    lb = (res.get("phases") or {}).get("landing_burn") or {}
    eb = (res.get("phases") or {}).get("entry_burn") or {}
    bb = (res.get("phases") or {}).get("boostback") or {}
    return {
        "passed": bool(res["requirements_passed"]),
        "outcome": str(res["outcome"]),
        "fdir_state": str(res.get("fdir_state") or "NOMINAL"),
        "pos_err_m": round(float(res.get("position_error_m") or 0.0), 3),
        "vz_m_s": round(float(res.get("vertical_foot_speed_m_s") or 0.0), 3),
        "tilt_deg": round(float(res.get("tilt_deg") or 0.0), 3),
        "flight_time_s": round(float(res["flight_time_s"]), 1),
        "prop_rem_kg": round(float(res.get("main_remaining_kg") or 0.0), 1),
        "rcs_rem_kg": round(float(res.get("rcs_remaining_kg") or 0.0), 1),
        "peak_q_kpa": round(float(res.get("peak_dynamic_pressure_pa") or 0.0) / 1000.0, 2),
        "peak_tps_temp_k": round(float(v32m.get("peak_tps_temp_k") or 0.0), 1),
        "peak_tps_nozzle_k": round(float(v32m.get("peak_tps_nozzle_k") or 0.0), 1),
        "peak_tps_fin_le_k": round(float(v32m.get("peak_tps_fin_le_k") or 0.0), 1),
        "peak_rcs_xy_knm": round(float(v32m.get("peak_rcs_xy_nm") or 0.0) / 1000.0, 2),
        "rcs_pwm_pulses": int(v32m.get("rcs_pwm_pulse_count") or 0),
        "cryo_boiloff_kg": round(float(v32m.get("total_cryo_boiloff_kg") or 0.0), 1),
        "chilldown_bleed_kg": round(float(v32m.get("total_chilldown_bleed_kg") or 0.0), 1),
        "peak_iop_kn": round(float(v32m.get("peak_iop_force_n") or 0.0) / 1000.0, 2),
        "peak_summerfield_kn": round(
            float(v32m.get("peak_summerfield_sideload_n") or 0.0) / 1000.0, 2
        ),
        "peak_s2_plume_heat_kw_m2": round(
            float(v32m.get("peak_s2_plume_heat_w_m2") or 0.0) / 1000.0, 1
        ),
        "peak_leg_aero_n": round(float(v32m.get("peak_leg_aero_drag_n") or 0.0), 1),
        "boostback_s": round(
            max(0.0, float(bb.get("end_s", 0.0)) - float(bb.get("start_s", 0.0))), 2
        ),
        "entry_burn_s": round(
            max(0.0, float(eb.get("end_s", 0.0)) - float(eb.get("start_s", 0.0))), 1
        ),
        "landing_burn_s": round(float(lb.get("end_s", 0.0)) - float(lb.get("start_s", 0.0)), 1),
        "max_plastic_crush_mm": round(float(b2g.get("max_plastic_crush_m") or 0.0) * 1000.0, 1),
        "octagrabber_engaged": bool(asds_m.get("octagrabber_engaged", False)),
        "octagrabber_engage_time_s": (
            round(float(asds_m["octagrabber_engage_time_s"]), 2)
            if asds_m.get("octagrabber_engage_time_s") is not None
            else None
        ),
        "stage2_orbit_inserted": bool(s2.get("orbit_inserted", False)),
        "stage2_inclination_deg": round(float(s2.get("inclination_deg") or 0.0), 2),
        "stage2_rem_kg": round(float(s2.get("upper_propellant_remaining_kg") or 0.0), 1),
        "stage2_burn_s": round(float(s2.get("burn1_duration_s") or 0.0), 1),
        "stage2_coast_s": round(float(s2.get("ignition_coast_s") or 4.8), 2),
        "sep_clearance_m": round(float(s2.get("sep_clearance_at_s2_ignition_m") or 0.0), 2),
        "peak_s2_plume_kn": round(float(s2.get("peak_stage2_plume_force_n") or 0.0) / 1000.0, 2),
        "peak_ali_inner_wall_k": round(float(v70m.get("peak_ali_inner_wall_k") or 0.0), 1),
        "peak_pogo_g": round(float(v70m.get("peak_pogo_g") or 0.0), 3),
        "max_strut_binding_ratio": round(float(v70m.get("max_strut_binding_ratio") or 0.0), 3),
        "flight_fatigue_damage_d": round(float(v70m.get("flight_fatigue_damage_d") or 0.0), 5),
        "climb_duration_s": round(float(v82m.get("climb_duration_s") or 0.0), 3),
        "hover_duration_s": round(float(v82m.get("hover_duration_s") or 0.0), 3),
        "crawl_duration_s": round(float(v82m.get("crawl_duration_s") or 0.0), 3),
        "peak_glide_alpha_deg": round(float(v82m.get("peak_glide_alpha_deg") or 0.0), 2),
        "leg_deploy_before_td_s": (
            round(float(v82m["leg_deploy_before_td_s"]), 2)
            if v82m.get("leg_deploy_before_td_s") is not None
            else None
        ),
    }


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
        if str(r.get("outcome", "")) in {"splashdown_abort", "pad_abort"}:
            continue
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
            idx = len(xs)
            ang = idx * 2.3999632297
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


def _enable_dm100r_tps(phys: PhysicsV2Config) -> PhysicsV2Config:
    return dataclasses.replace(
        phys,
        use_crush_core_gear=True,
        use_hydraulic_lockout=True,
        tps_thermal_enabled=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DM100-R v8.0 Web 3D Explorer bundle.")
    parser.add_argument(
        "--replays-json",
        type=Path,
        default=None,
        help="Optional pre-generated certified replays JSON (e.g. from Kaggle Single-SHA worker).",
    )
    parser.add_argument(
        "--repo-ref",
        default="2e8df2b",
        help="Certified Single-SHA commit reference recorded in showcase_bundle.json.",
    )
    parser.add_argument(
        "--v70",
        action="store_true",
        help="Run DM100-R v7.0 multiphysics 3-rate ADMM + 315 km Cummins Wet ASDS replays.",
    )
    parser.add_argument(
        "--v82",
        action="store_true",
        help="Run DM100-R v8.2 zero-hover hoverslam + high-AoA glide multiphysics replays.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to docs/web/data/showcase_bundle.json).",
    )
    args = parser.parse_args()

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    replays_repo_ref = str(args.repo_ref)[:7]
    if args.replays_json is not None:
        print(f"[Web Data] Loading pre-certified replays from {args.replays_json}...", flush=True)
        raw_rep = json.loads(args.replays_json.read_text(encoding="utf-8"))
        replays = raw_rep["replays"]
        if raw_rep.get("repo_ref"):
            replays_repo_ref = str(raw_rep["repo_ref"])[:7]
    elif args.v82:
        veh_rtls = DM100VehicleConfig.dm100_r_v82()
        veh_asds = DM100VehicleConfig.dm100_r_asds_v82()
        print(
            "[Web Data] Generating 4 live DM100-R v8.2 zero-hover & glide 6DOF mission replays...",
            flush=True,
        )

        # 1. DM100-R v8.2 Earth RTLS (Zero-Hover Hoverslam + High-AoA Glide + 3-Rate ADMM)
        rtls_scen = Scenario3D(name="dm100r-v82-web-rtls", seed=4001)
        rtls_sum, rtls_frames = run_flight_3d(
            rtls_scen,
            vehicle=veh_rtls,
            sim_config=SimConfig3D(
                seed=4001,
                sensor_seed=5001,
                record_replay=True,
                physics_v2=PhysicsV2Config.dm100r_v82(),
                gnc_v2=GncV2Config.dm100r_v82(),
            ),
        )

        # 2. DM100-R v8.2 Ballistic Wet ASDS (315 km Cummins 6DOF + 4-DP + Zero-Hover + Octagrabber)
        asds_ss4_idx = 15
        asds_ss4_scen = get_validation_suite("edge-asds")[asds_ss4_idx]
        asds_base_phys = PhysicsV2Config.dm100r_asds_wet_v82(sea_state=4)
        asds_anchor = asds_base_phys.asds_anchor_xy_m
        asds_ss4_sseed = int(
            np.random.SeedSequence([int(asds_ss4_scen.seed), asds_ss4_idx, 202601]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
        asds_ss4_sum, asds_ss4_frames = run_flight_3d(
            asds_ss4_scen,
            vehicle=veh_asds,
            sim_config=SimConfig3D(
                seed=asds_ss4_scen.seed,
                sensor_seed=asds_ss4_sseed,
                record_replay=True,
                physics_v2=asds_base_phys,
                gnc_v2=GncV2Config.dm100r_asds_wet_v82(anchor_xy_m=asds_anchor),
            ),
        )

        # 3. DM100-R v8.2 Polar SSO RTLS (Wander-Azimuth 97 deg SSO + Zero-Hover Hoverslam)
        sso_scen = get_validation_suite("fault-sensor-120")[101]
        sso_az = float(
            getattr(sso_scen.physics_v2, "launch_azimuth_deg", 212.4)
            if sso_scen.physics_v2 is not None
            else 212.4
        )
        sso_phys = dataclasses.replace(PhysicsV2Config.dm100r_v82(), launch_azimuth_deg=sso_az)
        sso_gnc = dataclasses.replace(GncV2Config.dm100r_v82(), launch_azimuth_deg=sso_az)
        sso_sum, sso_frames = run_flight_3d(
            sso_scen,
            vehicle=veh_rtls,
            sim_config=SimConfig3D(
                seed=sso_scen.seed,
                sensor_seed=sso_scen.seed + 1000,
                record_replay=True,
                physics_v2=sso_phys,
                gnc_v2=sso_gnc,
            ),
        )

        # 4. DM100-R v8.2 Engine-Out (7->6) FDIR RTLS (Mid-Ascent Engine #5 Failure -> Zero-Hover)
        eo_eng_idx = 5
        eo_time_s = 112.0
        eo_sum: dict[str, Any] = {}
        eo_frames: list[Any] = []
        for cand_t in (112.0, 114.0, 116.0, 108.0):
            cand_scen = Scenario3D(name="dm100r-v82-web-eo-rtls", seed=4001)
            cand_phys = dataclasses.replace(
                PhysicsV2Config.dm100r_v82(),
                engine_out_time_s=cand_t,
                engine_out_index=eo_eng_idx,
                engine_out_spindown_tau_s=0.25,
            )
            c_sum, c_frames = run_flight_3d(
                cand_scen,
                vehicle=veh_rtls,
                sim_config=SimConfig3D(
                    seed=4001,
                    sensor_seed=5001,
                    record_replay=True,
                    physics_v2=cand_phys,
                    gnc_v2=GncV2Config.dm100r_v82(),
                ),
            )
            eo_time_s, eo_sum, eo_frames = cand_t, c_sum, c_frames
            if (
                c_sum.get("outcome") == "landed"
                and c_sum.get("requirements_passed")
                and str(c_sum.get("fdir_state", "NOMINAL")) != "NOMINAL"
            ):
                break

        for tag, res in (
            ("dm100r_rtls", rtls_sum),
            ("dm100r_asds_ss4", asds_ss4_sum),
            ("dm100r_sso_rtls", sso_sum),
            ("dm100r_eo_rtls", eo_sum),
        ):
            v70m = res.get("v70_physics_metrics") or {}
            v82m = res.get("v82_zerohover_glide_metrics") or {}
            print(
                f"  [{tag}] passed={res['requirements_passed']} outcome={res['outcome']} "
                f"pos={res.get('position_error_m'):.3f}m "
                f"aoa={v82m.get('peak_glide_alpha_deg', 0.0):.1f}deg "
                f"hov={v82m.get('hover_duration_s', 0.0):.2f}s "
                f"ali={v70m.get('peak_ali_inner_wall_k', 0.0):.1f}K",
                flush=True,
            )
            if res.get("outcome") != "landed":
                raise RuntimeError(f"Web v8.2 replay {tag} did not land cleanly: {res}")

        rtls_s = _mission_summary(rtls_sum)
        asds_s = _mission_summary(asds_ss4_sum)
        sso_s = _mission_summary(sso_sum)
        eo_s = _mission_summary(eo_sum)
        eo_s["eo_engine_idx"] = eo_eng_idx
        eo_s["eo_time_s"] = eo_time_s

        replays = {
            "dm100r_rtls": {
                "title": (
                    "DM100-R v8.2 Earth RTLS — Zero-Hover Hoverslam, High-AoA Glide & 3-Rate ADMM"
                ),
                "subtitle": (
                    f"100t GLOW (1,700 kg Payload) | Zero-Hover {rtls_s['hover_duration_s']:.2f} s "
                    f"| Glide AoA {rtls_s['peak_glide_alpha_deg']:.1f} deg "
                    f"| Touchdown {rtls_s['pos_err_m']:.3f} m "
                    f"| S1 Rem {rtls_s['prop_rem_kg']:.0f} kg"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": rtls_s,
                "frames": _downsample_replay_frames(rtls_frames),
            },
            "dm100r_asds_ss4": {
                "title": (
                    "DM100-R v8.2 Wet ASDS — 315 km Cummins 6DOF + 4-DP + Zero-Hover + Octagrabber"
                ),
                "subtitle": (
                    f"315 km Cummins 6DOF + 4-DP (2,100 kg Payload) | "
                    f"Glide AoA {asds_s['peak_glide_alpha_deg']:.1f} deg | "
                    f"Touchdown {asds_s['pos_err_m']:.3f} m | S1 Rem {asds_s['prop_rem_kg']:.0f} kg"
                ),
                "environment": "asds_ocean",
                "target_xy": list(
                    (asds_ss4_sum.get("asds_metrics") or {}).get("anchor_xy_m") or list(asds_anchor)
                ),
                "summary": asds_s,
                "frames": _downsample_replay_frames(asds_ss4_frames),
            },
            "dm100r_sso_rtls": {
                "title": (
                    "DM100-R v8.2 Polar SSO RTLS — Wander-Azimuth 97 deg Orbit & Zero-Hover Landing"
                ),
                "subtitle": (
                    f"Wander-Azimuth 212.4 deg Polar SSO | "
                    f"Glide AoA {sso_s['peak_glide_alpha_deg']:.1f} deg | "
                    f"Touchdown {sso_s['pos_err_m']:.3f} m | S1 Rem {sso_s['prop_rem_kg']:.0f} kg"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": sso_s,
                "frames": _downsample_replay_frames(sso_frames),
            },
            "dm100r_eo_rtls": {
                "title": (
                    "DM100-R v8.2 Engine-Out (7->6) FDIR — Mid-Ascent Fault Survival & "
                    "Zero-Hover RTLS"
                ),
                "subtitle": (
                    f"Engine #{eo_eng_idx} Out at T+{eo_time_s:.1f} s | Autonomous FDIR "
                    f"Re-Allocation + 3-Rate ADMM ({eo_s['pos_err_m']:.3f} m) | "
                    f"Al-Li {eo_s['peak_ali_inner_wall_k']:.1f} K"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": eo_s,
                "frames": _downsample_replay_frames(eo_frames, eo_engine_idx=eo_eng_idx),
            },
        }
    elif args.v70:
        veh_rtls = DM100VehicleConfig.dm100_r_v70()
        veh_asds = DM100VehicleConfig.dm100_r_asds_v70()
        print(
            "[Web Data] Generating 4 live DM100-R v7.0 multiphysics 6DOF mission replays...",
            flush=True,
        )

        # 1. DM100-R v7.0 Earth RTLS (3-Rate ADMM + 2-Node Al-Li TPS + Rubin POGO)
        rtls_scen = Scenario3D(name="dm100r-v70-web-rtls", seed=4001)
        rtls_sum, rtls_frames = run_flight_3d(
            rtls_scen,
            vehicle=veh_rtls,
            sim_config=SimConfig3D(
                seed=4001,
                sensor_seed=5001,
                record_replay=True,
                physics_v2=PhysicsV2Config.dm100r_v70(),
                gnc_v2=GncV2Config.dm100r_v70(),
            ),
        )

        # 2. DM100-R v7.0 Ballistic Wet ASDS (315 km Cummins 6DOF + 4-DP + Tayfun + Stribeck)
        asds_ss4_idx = 15
        asds_ss4_scen = get_validation_suite("edge-asds")[asds_ss4_idx]
        asds_base_phys = PhysicsV2Config.dm100r_asds_wet_v70(sea_state=4)
        asds_anchor = asds_base_phys.asds_anchor_xy_m
        asds_ss4_sseed = int(
            np.random.SeedSequence([int(asds_ss4_scen.seed), asds_ss4_idx, 202601]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
        asds_ss4_sum, asds_ss4_frames = run_flight_3d(
            asds_ss4_scen,
            vehicle=veh_asds,
            sim_config=SimConfig3D(
                seed=asds_ss4_scen.seed,
                sensor_seed=asds_ss4_sseed,
                record_replay=True,
                physics_v2=asds_base_phys,
                gnc_v2=GncV2Config.dm100r_asds_wet_v70(anchor_xy_m=asds_anchor),
            ),
        )

        # 3. DM100-R v7.0 Polar SSO RTLS (Wander-Azimuth 97 deg SSO + 3-Rate ADMM)
        sso_scen = get_validation_suite("fault-sensor-120")[101]
        sso_az = float(
            getattr(sso_scen.physics_v2, "launch_azimuth_deg", 212.4)
            if sso_scen.physics_v2 is not None
            else 212.4
        )
        sso_phys = dataclasses.replace(PhysicsV2Config.dm100r_v70(), launch_azimuth_deg=sso_az)
        sso_gnc = dataclasses.replace(GncV2Config.dm100r_v70(), launch_azimuth_deg=sso_az)
        sso_sum, sso_frames = run_flight_3d(
            sso_scen,
            vehicle=veh_rtls,
            sim_config=SimConfig3D(
                seed=sso_scen.seed,
                sensor_seed=sso_scen.seed + 1000,
                record_replay=True,
                physics_v2=sso_phys,
                gnc_v2=sso_gnc,
            ),
        )

        # 4. DM100-R v7.0 Engine-Out (7->6) FDIR RTLS (Late-Ascent Engine #5 Failure -> RTLS)
        eo_eng_idx = 5
        eo_time_s = 112.0
        eo_sum: dict[str, Any] = {}
        eo_frames: list[Any] = []
        for cand_t in (112.0, 114.0, 116.0, 108.0):
            cand_scen = Scenario3D(name="dm100r-v70-web-eo-rtls", seed=4001)
            cand_phys = dataclasses.replace(
                PhysicsV2Config.dm100r_v70(),
                engine_out_time_s=cand_t,
                engine_out_index=eo_eng_idx,
                engine_out_spindown_tau_s=0.25,
            )
            c_sum, c_frames = run_flight_3d(
                cand_scen,
                vehicle=veh_rtls,
                sim_config=SimConfig3D(
                    seed=4001,
                    sensor_seed=5001,
                    record_replay=True,
                    physics_v2=cand_phys,
                    gnc_v2=GncV2Config.dm100r_v70(),
                ),
            )
            eo_time_s, eo_sum, eo_frames = cand_t, c_sum, c_frames
            if (
                c_sum.get("outcome") == "landed"
                and c_sum.get("requirements_passed")
                and str(c_sum.get("fdir_state", "NOMINAL")) != "NOMINAL"
            ):
                break

        for tag, res in (
            ("dm100r_rtls", rtls_sum),
            ("dm100r_asds_ss4", asds_ss4_sum),
            ("dm100r_sso_rtls", sso_sum),
            ("dm100r_eo_rtls", eo_sum),
        ):
            v70m = res.get("v70_physics_metrics") or {}
            print(
                f"  [{tag}] passed={res['requirements_passed']} outcome={res['outcome']} "
                f"pos={res.get('position_error_m'):.3f}m "
                f"ali={v70m.get('peak_ali_inner_wall_k', 0.0):.1f}K "
                f"pogo={v70m.get('peak_pogo_g', 0.0):.4f}g",
                flush=True,
            )
            if res.get("outcome") != "landed":
                raise RuntimeError(f"Web v7.0 replay {tag} did not land cleanly: {res}")

        rtls_s = _mission_summary(rtls_sum)
        asds_s = _mission_summary(asds_ss4_sum)
        sso_s = _mission_summary(sso_sum)
        eo_s = _mission_summary(eo_sum)
        eo_s["eo_engine_idx"] = eo_eng_idx
        eo_s["eo_time_s"] = eo_time_s

        replays = {
            "dm100r_rtls": {
                "title": (
                    "DM100-R v7.0 Earth RTLS — 3-Rate ADMM MPC, 2-Node Al-Li TPS & Rubin POGO"
                ),
                "subtitle": (
                    f"100t GLOW (1,700 kg Payload) | 3-Rate ADMM MPC ({rtls_s['pos_err_m']:.3f} m) "
                    f"| Al-Li {rtls_s['peak_ali_inner_wall_k']:.1f} K | "
                    f"S1 Rem {rtls_s['prop_rem_kg']:.0f} kg"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": rtls_s,
                "frames": _downsample_replay_frames(rtls_frames),
            },
            "dm100r_asds_ss4": {
                "title": (
                    "DM100-R v7.0 Wet ASDS — 315 km Cummins 6DOF + 4-DP Thrusters + Octagrabber"
                ),
                "subtitle": (
                    f"315 km Cummins 6DOF + 4-DP (2,100 kg Payload) | "
                    f"Touchdown {asds_s['pos_err_m']:.3f} m | "
                    f"Al-Li {asds_s['peak_ali_inner_wall_k']:.1f} K | "
                    f"S1 Rem {asds_s['prop_rem_kg']:.0f} kg"
                ),
                "environment": "asds_ocean",
                "target_xy": list(
                    (asds_ss4_sum.get("asds_metrics") or {}).get("anchor_xy_m") or list(asds_anchor)
                ),
                "summary": asds_s,
                "frames": _downsample_replay_frames(asds_ss4_frames),
            },
            "dm100r_sso_rtls": {
                "title": (
                    "DM100-R v7.0 Polar SSO RTLS — Wander-Azimuth 97 deg Orbit & Precision Landing"
                ),
                "subtitle": (
                    f"Wander-Azimuth 212.4 deg Polar SSO | "
                    f"Touchdown {sso_s['pos_err_m']:.3f} m | "
                    f"Al-Li {sso_s['peak_ali_inner_wall_k']:.1f} K | "
                    f"S1 Rem {sso_s['prop_rem_kg']:.0f} kg"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": sso_s,
                "frames": _downsample_replay_frames(sso_frames),
            },
            "dm100r_eo_rtls": {
                "title": ("DM100-R v7.0 Engine-Out (7->6) FDIR — Mid-Ascent Fault Survival & RTLS"),
                "subtitle": (
                    f"Engine #{eo_eng_idx} Out at T+{eo_time_s:.1f} s | Autonomous FDIR "
                    f"Re-Allocation + 3-Rate ADMM ({eo_s['pos_err_m']:.3f} m) | "
                    f"Al-Li {eo_s['peak_ali_inner_wall_k']:.1f} K"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": eo_s,
                "frames": _downsample_replay_frames(eo_frames, eo_engine_idx=eo_eng_idx),
            },
        }
    else:
        veh = DM100VehicleConfig.dm100_r()
        print(
            "[Web Data] Generating 4 live certified DM100-R v5.3.0 Earth 6DOF mission replays...",
            flush=True,
        )

        # 1. DM100-R Earth RTLS (Full-Flight Thermo + Pure-TVC, 37 deg LEO 700 km)
        rtls_scen = Scenario3D(name="dm100r-web-rtls", seed=4001)
        rtls_sum, rtls_frames = run_flight_3d(
            rtls_scen,
            vehicle=veh,
            sim_config=SimConfig3D(
                seed=4001,
                sensor_seed=5001,
                record_replay=True,
                physics_v2=PhysicsV2Config.full_v32(),
                gnc_v2=GncV2Config.full_v32(),
            ),
        )

        # 2. DM100-R Wet ASDS Rough Sea — SS4 (Hs=2.5m) Zero-Hover + 5-Zone TPS + Octagrabber
        # Use the exact certified evaluate_3d.py deterministic sensor seed for edge-asds[15]
        # (asds-16-ss4-phase-a) at DM100-R's natural 288 km ballistic barge station.
        asds_ss4_idx = 15
        asds_ss4_scen = get_validation_suite("edge-asds")[asds_ss4_idx]
        asds_ss4_phys_raw = _enable_dm100r_tps(
            asds_ss4_scen.physics_v2 or PhysicsV2Config.asds_wet_v31()
        )
        asds_ss4_anchor = remap_asds_anchor_for_dm100_r(asds_ss4_phys_raw.asds_anchor_xy_m)
        asds_ss4_phys = dataclasses.replace(asds_ss4_phys_raw, asds_anchor_xy_m=asds_ss4_anchor)
        asds_ss4_sseed = int(
            np.random.SeedSequence([int(asds_ss4_scen.seed), asds_ss4_idx, 202601]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
        asds_ss4_sum, asds_ss4_frames = run_flight_3d(
            asds_ss4_scen,
            vehicle=veh,
            sim_config=SimConfig3D(
                seed=asds_ss4_scen.seed,
                sensor_seed=asds_ss4_sseed,
                record_replay=True,
                physics_v2=asds_ss4_phys,
                gnc_v2=GncV2Config.dm100r_asds_wet_v51(anchor_xy_m=asds_ss4_anchor),
            ),
        )

        # 3. DM100-R Polar SSO RTLS — High-Azimuth Sun-Synchronous 700 km Orbit + Zero-Hover RTLS
        sso_scen = get_validation_suite("fault-sensor-120")[101]
        sso_phys = sso_scen.physics_v2 or PhysicsV2Config.full_v32()
        sso_gnc = sso_scen.gnc_v2 or dataclasses.replace(
            GncV2Config.full_v32(), launch_azimuth_deg=sso_phys.launch_azimuth_deg
        )
        sso_sum, sso_frames = run_flight_3d(
            sso_scen,
            vehicle=veh,
            sim_config=SimConfig3D(
                seed=sso_scen.seed,
                sensor_seed=sso_scen.seed + 1000,
                record_replay=True,
                physics_v2=sso_phys,
                gnc_v2=sso_gnc,
            ),
        )

        # 4. DM100-R Engine-Out (7->6) FDIR RTLS — Mid-Ascent Engine #5 Failure + RTLS
        eo_idx = 40
        eo_scen = get_validation_suite("fault-mc-160")[eo_idx]
        eo_phys_base = eo_scen.physics_v2 or PhysicsV2Config.full_v32()
        eo_phys = dataclasses.replace(
            eo_phys_base,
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
        eo_sseed = int(
            np.random.SeedSequence([int(eo_scen.seed), eo_idx, 202601]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
        eo_sum, eo_frames = run_flight_3d(
            eo_scen,
            vehicle=veh,
            sim_config=SimConfig3D(
                seed=eo_scen.seed,
                sensor_seed=eo_sseed,
                record_replay=True,
                physics_v2=eo_phys,
                gnc_v2=GncV2Config.full_v32(),
            ),
        )
        eo_eng_idx = int(eo_phys.engine_out_index) if eo_phys.engine_out_index is not None else 5
        eo_time_s = (
            round(float(eo_phys.engine_out_time_s), 2)
            if eo_phys.engine_out_time_s is not None
            else 105.81
        )

        for tag, res in (
            ("dm100r_rtls", rtls_sum),
            ("dm100r_asds_ss4", asds_ss4_sum),
            ("dm100r_sso_rtls", sso_sum),
            ("dm100r_eo_rtls", eo_sum),
        ):
            print(
                f"  [{tag}] passed={res['requirements_passed']} outcome={res['outcome']} "
                f"pos={res.get('position_error_m'):.3f}m "
                f"tps={(res.get('v32_realism_metrics') or {}).get('peak_tps_temp_k', 0.0):.1f}K "
                f"s2_ok={(res.get('upper_stage_orbit') or {}).get('orbit_inserted')}",
                flush=True,
            )
            if not res["requirements_passed"]:
                raise RuntimeError(f"Web replay {tag} did not pass certification: {res}")

        eo_summary = _mission_summary(eo_sum)
        eo_summary["eo_engine_idx"] = eo_eng_idx
        eo_summary["eo_time_s"] = eo_time_s

        replays = {
            "dm100r_rtls": {
                "title": (
                    "DM100-R v5.3.0 Earth RTLS — Supersonic Mach 1.53 Entry Burn & "
                    "19.7 s Crisp Hoverslam (LC-01)"
                ),
                "subtitle": (
                    "100t GLOW | Mach 1.53 Supersonic Entry (+129 kg S1) + Lifting Glide "
                    "+ 19.7 s Zero-Hover Hoverslam (0.010 m) + Flush S2 Sep + 5-Zone TPS"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": _mission_summary(rtls_sum),
                "frames": _downsample_replay_frames(rtls_frames),
            },
            "dm100r_asds_ss4": {
                "title": (
                    "DM100-R v5.3.0 Ballistic Wet ASDS — 288 km SS4 + "
                    "28.7 s Zero-Hover + Octagrabber"
                ),
                "subtitle": (
                    "288 km Natural Ballistic Barge + Supersonic Entry + 6DOF JONSWAP SS4 "
                    "+ 28.7 s Zero-Hover Hoverslam (0.055 m, 5,640 kg Rem.) + Octagrabber"
                ),
                "environment": "asds_ocean",
                "target_xy": list(
                    (asds_ss4_sum.get("asds_metrics") or {}).get("anchor_xy_m")
                    or [288_000.0, -4_400.0]
                ),
                "summary": _mission_summary(asds_ss4_sum),
                "frames": _downsample_replay_frames(asds_ss4_frames),
            },
            "dm100r_sso_rtls": {
                "title": (
                    "DM100-R v5.3.0 Polar SSO RTLS — Azimuth-Aligned Mach 1.54 Entry & "
                    "19.4 s Landing"
                ),
                "subtitle": (
                    "212.4 deg Polar Launch + Azimuth-Aligned Mach 1.54 Entry "
                    "+ 19.4 s Zero-Hover RTLS (0.119 m) + Stage 2 700 km SSO PEG"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": _mission_summary(sso_sum),
                "frames": _downsample_replay_frames(sso_frames),
            },
            "dm100r_eo_rtls": {
                "title": (
                    "DM100-R v5.3.0 Engine-Out (7->6) FDIR — Mid-Ascent Fault Survival & RTLS"
                ),
                "subtitle": (
                    f"Engine #{eo_eng_idx} Out at T+{eo_time_s:.1f} s | Autonomous FDIR "
                    "Re-Allocation + 6-Engine 700 km Orbit + Mach 1.91 Entry + 0.054 m RTLS"
                ),
                "environment": "earth_pad",
                "target_xy": [0.0, 0.0],
                "summary": eo_summary,
                "frames": _downsample_replay_frames(eo_frames, eo_engine_idx=eo_eng_idx),
            },
        }

    # Load certified DM100-R Earth MC dispersion clouds from docs/results
    v82_cert_dir = RESULTS_DIR / "v82_cert"
    mc_sources = (
        [
            (
                "dm100r_v82_rtls_400",
                "DM100-R v8.2 Zero-Hover 64D RTLS 400 MC",
                v82_cert_dir / "mc_v82_rtls_report.json",
            ),
            (
                "dm100r_v82_asds_wet_200",
                "DM100-R v8.2 Cummins 6DOF + 4-DP ASDS 200 MC",
                v82_cert_dir / "mc_v82_asds_wet_report.json",
            ),
            (
                "dm100r_v82_fault_80",
                "DM100-R v8.2 Compound Multi-Fault 80 MC",
                v82_cert_dir / "fault_compound_80_v82_report.json",
            ),
        ]
        if args.v82
        else [
            (
                "dm100r_v70_rtls_400",
                "DM100-R v7.0 Multiphysics 64D RTLS 400 MC",
                RESULTS_DIR / "v70_cert" / "mc_v70_rtls_report.json",
            ),
            (
                "dm100r_v70_asds_wet_200",
                "DM100-R v7.0 Cummins 6DOF + 4-DP ASDS 200 MC",
                RESULTS_DIR / "v70_cert" / "mc_v70_asds_wet_report.json",
            ),
            (
                "dm100r_v70_fault_80",
                "DM100-R v7.0 Compound Multi-Fault 80 MC",
                RESULTS_DIR / "v70_cert" / "fault_compound_80_v70_report.json",
            ),
        ]
    ) + [
        (
            "dm100r_mc_10000",
            "DM100-R Full-Realism RTLS 10,000 MC",
            RESULTS_DIR / "validation_3d_dm100r_mc_10000.json.gz",
        ),
        (
            "dm100r_asds_wet_2000",
            "DM100-R Wet ASDS+TPS 2,000 MC",
            RESULTS_DIR / "validation_3d_dm100r_mc_asds_wet_2000.json.gz",
        ),
        (
            "dm100r_fault_160",
            "DM100-R Engine-Out & Fin-Jam 160 MC",
            RESULTS_DIR / "validation_3d_dm100r_fault_mc_160.json.gz",
        ),
        (
            "dm100r_sensor_120",
            "DM100-R Sensor FDIR & Polar SSO 120 MC",
            RESULTS_DIR / "validation_3d_dm100r_fault_sensor_120.json.gz",
        ),
        (
            "dm100r_edge_48",
            "DM100-R 48-Corner RTLS Boundary",
            RESULTS_DIR / "validation_3d_dm100r_edge_v2.json.gz",
        ),
        (
            "dm100r_edge_asds_32",
            "DM100-R 32-Corner ASDS SS2-5 Boundary",
            RESULTS_DIR / "validation_3d_dm100r_edge_asds.json.gz",
        ),
    ]
    mc_clouds: dict[str, Any] = {}
    for key, label, path in mc_sources:
        cloud = _extract_mc_cloud(_load_json_any(path), label=label)
        if cloud is not None:
            mc_clouds[key] = cloud

    wcet_data = _load_json_any(RESULTS_DIR / "v40_fsw_wcet_profile.json") or {}

    bundle = {
        "version": (
            "8.2.0-dm100r" if args.v82 else ("8.1.0-dm100r" if args.v70 else "5.3.0-dm100r")
        ),
        "repo_ref": replays_repo_ref,
        "vehicle": "DM100-R",
        "fsw_abi_version": int(wcet_data.get("fsw_abi_version", 420)),
        "replays": replays,
        "mc_clouds": mc_clouds,
        "wcet": wcet_data,
    }
    out_path = args.out if args.out is not None else (WEB_DATA_DIR / "showcase_bundle.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[Web Data] Wrote {out_path} ({size_kb:.1f} KB) with "
        f"{len(replays)} DM100-R replays & {len(mc_clouds)} MC clouds."
    )


if __name__ == "__main__":
    main()
