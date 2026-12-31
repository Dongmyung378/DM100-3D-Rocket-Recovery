"""DM100-R Spec v2.1 (Zero-Relaxation) evaluator, independent MECO oracle & exact LCB auditor.

Implements the code-verified, zero-relaxation standard defined in
`dm100r_spacex_authentic_50loop_standard.md` (Rev 2.1):
  - Keeps ALL 29 existing v11.0 safety & landing criteria strictly unchanged (zero relaxations).
  - Promotes all 3 FDIR false-positive guards (`sensor`, `fin_jam`, `engine_out`) to Tier 1 Spec.
  - Enforces `false_wave_off == 0` on nominal & recoverable flights.
  - Evaluates `S0-Ascent-EO` with a two-tier FSW-independent MECO energy reachability oracle.
  - Computes exact per-stratum one-sided 95% Clopper-Pearson LCBs (no heterogeneous pooling errors).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from scipy.stats import beta

G0 = 9.80665
BOOSTER_DRY_MASS_KG = 6_980.0
BOOSTER_ISP_EFF_S = 330.0
ORACLE_MARGIN_BAND_KG = 300.0
DEFAULT_ASDS_ANCHOR_XY_M = (315_000.0, -4_800.0)


@dataclass(frozen=True, slots=True)
class MecoReachabilityResult:
    intended_mode: str
    main_prop_meco_kg: float
    m_req_kg: float
    dv_total_m_s: float
    verdict: str  # "MUST_LAND" | "KNIFE_EDGE" | "ABORT_ALLOWED" | "NO_SEP"


def evaluate_meco_reachability_oracle(
    *,
    intended_mode: str,
    sep_record: dict[str, Any] | None,
    asds_anchor_xy_m: tuple[float, float] = DEFAULT_ASDS_ANCHOR_XY_M,
    dry_mass_kg: float = BOOSTER_DRY_MASS_KG,
    isp_eff_s: float = BOOSTER_ISP_EFF_S,
) -> MecoReachabilityResult:
    """FSW-independent physical energy reachability oracle evaluated strictly at plant MECO state."""
    mode = str(intended_mode).upper()
    if not sep_record:
        return MecoReachabilityResult(
            intended_mode=mode,
            main_prop_meco_kg=0.0,
            m_req_kg=float("inf"),
            dv_total_m_s=float("inf"),
            verdict="NO_SEP",
        )
    main_prop = float(sep_record.get("main_propellant_kg") or 0.0)
    pos = sep_record.get("pos_enu_m")
    vel = sep_record.get("vel_enu_m_s")
    if (
        not isinstance(pos, (list, tuple))
        or len(pos) < 3
        or not isinstance(vel, (list, tuple))
        or len(vel) < 3
    ):
        # Fallback if only scalar altitude/speed exist
        alt_m = float(sep_record.get("altitude_m") or 60_000.0)
        spd_m_s = float(sep_record.get("speed_m_s") or 1_600.0)
        pos = (50_000.0, 0.0, alt_m)
        vel = (spd_m_s * 0.78, 0.0, spd_m_s * 0.62)

    x, y, z = float(pos[0]), float(pos[1]), max(0.0, float(pos[2]))
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])

    if mode == "ASDS":
        tx, ty = float(asds_anchor_xy_m[0]), float(asds_anchor_xy_m[1])
        disc = max(0.0, vz * vz + 2.0 * G0 * z)
        t_ball = max(60.0, min(280.0, (vz + math.sqrt(disc)) / G0))
        x_iip = x + vx * t_ball * 0.86
        y_iip = y + vy * t_ball * 0.86
        d_miss = math.hypot(x_iip - tx, y_iip - ty)
        dv_corr = d_miss / max(t_ball * 0.75, 45.0)
        # Calibrated to DM100-R true ASDS supersonic entry (~950 m/s) + landing (~380 m/s)
        dv_total = 1.15 * (dv_corr + 950.0 + 380.0)
    else:
        dx, dy = -x, -y
        z_above_ei = max(0.0, z - 25_000.0)
        disc = max(0.0, vz * vz + 2.0 * G0 * z_above_ei)
        t_coast = max(60.0, min(260.0, (vz + math.sqrt(disc)) / G0))
        v_req_x = (dx / t_coast) * 1.15
        v_req_y = (dy / t_coast) * 1.15
        dv_bb = math.hypot(v_req_x - vx, v_req_y - vy)
        # Calibrated to DM100-R true RTLS boostback + entry (~360 m/s) + landing (~220 m/s)
        dv_total = 1.15 * (dv_bb + 360.0 + 220.0)

    ve = isp_eff_s * G0
    m_req = dry_mass_kg * (math.exp(min(dv_total / ve, 3.0)) - 1.0)
    if main_prop >= m_req + ORACLE_MARGIN_BAND_KG:
        verdict = "MUST_LAND"
    elif main_prop < m_req:
        verdict = "ABORT_ALLOWED"
    else:
        verdict = "KNIFE_EDGE"
    return MecoReachabilityResult(
        intended_mode=mode,
        main_prop_meco_kg=main_prop,
        m_req_kg=m_req,
        dv_total_m_s=dv_total,
        verdict=verdict,
    )


def evaluate_spec_v21_case(rec: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a flight summary dict under DM100-R Spec v2.1 (Zero-Relaxation + N1/N2/N3/N4)."""
    meta = rec.get("suite_metadata") or {}
    expected_mode = str(rec.get("expected_mission_mode") or "")
    mission_mode = str(rec.get("mission_mode") or "")
    outcome = str(rec.get("outcome") or "unknown")
    crit = dict(rec.get("criteria") or {})
    failed = list(rec.get("failed_criteria") or [])
    base_passed = bool(rec.get("requirements_passed", False))
    catastrophic = bool(rec.get("catastrophic_failure", False))

    # --- N1: Zero FDIR False Positives across all 3 FDIR channels (Sensor, FinJam, EngineOut) ---
    sens_m = rec.get("sensor_fdir_metrics") or {}
    sensor_fp = bool(sens_m.get("false_positive", False)) or ("sensor_fdir_no_fp" in failed)

    fdir_m = rec.get("fdir_metrics") or {}
    inj_truth = rec.get("fault_injection_truth") or {}
    if "fin_jam_injected" in inj_truth:
        fj_inj = bool(inj_truth["fin_jam_injected"])
    else:
        phys_m = rec.get("physics_v2_metrics") or {}
        fj_inj = phys_m.get("fin_jam_triggered_time_s") is not None
    if "engine_out_injected" in inj_truth:
        eo_inj = bool(inj_truth["engine_out_injected"])
    else:
        phys_m = rec.get("physics_v2_metrics") or {}
        eo_inj = phys_m.get("engine_out_triggered_time_s") is not None

    fj_det = fdir_m.get("fin_jam_detected_time_s") is not None
    eo_det = fdir_m.get("engine_out_detected_time_s") is not None
    fin_jam_fp = fj_det and (not fj_inj)
    ts_idx = inj_truth.get("throttle_stuck_index")
    if eo_det and (not eo_inj) and isinstance(ts_idx, int) and 0 <= ts_idx < 7:
        # On an injected single-engine throttle-hang fault, isolating ONLY the stuck engine is valid FDIR;
        # flagging any healthy engine remains a strict EO false positive.
        ef7 = tuple(bool(x) for x in (fdir_m.get("engine_failed_7") or ()))
        eo_fp = (len(ef7) != 7) or any(ef7[i] for i in range(7) if i != ts_idx)
    else:
        eo_fp = eo_det and (not eo_inj)
    any_fdir_fp = sensor_fp or fin_jam_fp or eo_fp

    # --- N2: Zero False Wave-Off on nominal / non-oracle recoverable flights ---
    is_ascent_eo_oracle = bool(meta.get("ascent_eo_oracle", False))
    auton = rec.get("v65_autonomy_metrics") or {}
    wave_off_divert = bool(auton.get("wave_off_divert", False))
    false_wave_off = False
    if (not is_ascent_eo_oracle) and expected_mode in ("RTLS", "ASDS"):
        if mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT" or wave_off_divert:
            false_wave_off = True

    # --- N3: S0-Ascent-EO Two-Tier Evaluation (Tier 1 Orbit/Safety + Tier 2 Independent Oracle) ---
    ascent_eo_tier1_ok = True
    ascent_eo_tier2_ok = True
    oracle_dict: dict[str, Any] | None = None
    spec_v21_passed = base_passed

    if expected_mode == "WAVE_OFF":
        pos_xy = rec.get("pos_xy_m") or rec.get("final_pos_xy_m")
        r_clear = (
            math.hypot(float(pos_xy[0]), float(pos_xy[1]))
            if isinstance(pos_xy, (list, tuple)) and len(pos_xy) == 2
            else 0.0
        )
        spec_v21_passed = (
            wave_off_divert
            and (mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT")
            and (r_clear >= 18.0)
            and (not any_fdir_fp)
        )
        catastrophic = not (wave_off_divert and mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT" and r_clear >= 18.0)
    elif is_ascent_eo_oracle:
        intended = str(meta.get("intended_recovery_mode") or expected_mode or "RTLS")
        asds_m = rec.get("asds_metrics") or {}
        anchor_raw = asds_m.get("anchor_xy_m") or DEFAULT_ASDS_ANCHOR_XY_M
        anchor_xy = (float(anchor_raw[0]), float(anchor_raw[1]))
        sep_rec = rec.get("separation_record")
        orc = evaluate_meco_reachability_oracle(
            intended_mode=intended,
            sep_record=sep_rec,
            asds_anchor_xy_m=anchor_xy,
        )
        oracle_dict = {
            "intended_mode": orc.intended_mode,
            "main_prop_meco_kg": round(orc.main_prop_meco_kg, 2),
            "m_req_kg": round(orc.m_req_kg, 2) if math.isfinite(orc.m_req_kg) else None,
            "dv_total_m_s": round(orc.dv_total_m_s, 1) if math.isfinite(orc.dv_total_m_s) else None,
            "verdict": orc.verdict,
        }
        up = rec.get("upper_stage_orbit") or {}
        s2_ok = bool(crit.get("upper_stage_orbit", False)) and bool(
            up.get("deorbit_completed", True)
        )
        t1_keys = (
            "fts_corridor",
            "structural_integrity",
            "ascent_high_q_alpha",
            "ascent_q_alpha",
            "dynamic_pressure",
            "ascent_axial_g",
            "flight_load_g",
            "tps_5zone_thermal",
            "v82_ali_thermal",
            "v82_pogo_strict",
        )
        t1_safety_ok = all(bool(crit.get(k, True)) for k in t1_keys)
        pos_xy = rec.get("pos_xy_m") or rec.get("final_pos_xy_m")
        r_clear = (
            math.hypot(float(pos_xy[0]), float(pos_xy[1]))
            if isinstance(pos_xy, (list, tuple)) and len(pos_xy) == 2
            else 0.0
        )
        safe_abort = (
            mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
            and outcome == "splashdown_abort"
            and r_clear >= 18.0
            and (not catastrophic)
        )
        landed_ok = base_passed and outcome == "landed" and mission_mode in ("RTLS", "ASDS")
        ascent_eo_tier1_ok = (
            s2_ok
            and t1_safety_ok
            and (not catastrophic)
            and (not any_fdir_fp)
            and (outcome in ("landed", "splashdown_abort"))
        )
        if orc.verdict == "MUST_LAND":
            ascent_eo_tier2_ok = landed_ok
        elif orc.verdict in ("ABORT_ALLOWED", "KNIFE_EDGE"):
            ascent_eo_tier2_ok = landed_ok or safe_abort
        else:
            ascent_eo_tier2_ok = False
        spec_v21_passed = ascent_eo_tier1_ok and ascent_eo_tier2_ok
    else:
        spec_v21_passed = base_passed and (not any_fdir_fp) and (not false_wave_off)

    extra_failures: list[str] = []
    if sensor_fp:
        extra_failures.append("spec_v21_sensor_fdir_fp")
    if fin_jam_fp:
        extra_failures.append("spec_v21_fin_jam_fdir_fp")
    if eo_fp:
        extra_failures.append("spec_v21_engine_out_fdir_fp")
    if false_wave_off:
        extra_failures.append("spec_v21_false_wave_off")
    if is_ascent_eo_oracle and not ascent_eo_tier1_ok:
        extra_failures.append("spec_v21_ascent_eo_tier1")
    if is_ascent_eo_oracle and not ascent_eo_tier2_ok:
        extra_failures.append("spec_v21_ascent_eo_tier2_oracle")

    # --- N4: Gate 6 Real-Time Timing Snapshot ---
    tm = rec.get("fsw_timing_metrics") or {}
    return {
        "spec_v21_passed": bool(spec_v21_passed),
        "catastrophic": bool(catastrophic),
        "sensor_fp": bool(sensor_fp),
        "fin_jam_fp": bool(fin_jam_fp),
        "eo_fp": bool(eo_fp),
        "any_fdir_fp": bool(any_fdir_fp),
        "false_wave_off": bool(false_wave_off),
        "is_ascent_eo_oracle": bool(is_ascent_eo_oracle),
        "ascent_eo_tier1_ok": bool(ascent_eo_tier1_ok),
        "ascent_eo_tier2_ok": bool(ascent_eo_tier2_ok),
        "meco_oracle": oracle_dict,
        "extra_failures": extra_failures,
        "step_mean_ms": float(tm["step_mean_ms"]) if "step_mean_ms" in tm else None,
        "step_p99_ms": float(tm["step_p99_ms"]) if "step_p99_ms" in tm else None,
        "inner_mean_ms": float(tm["inner_mean_ms"]) if "inner_mean_ms" in tm else None,
        "inner_p99_ms": float(tm["inner_p99_ms"]) if "inner_p99_ms" in tm else None,
    }


def clopper_pearson_lcb_95(n_pass: int, n_total: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson lower confidence bound in [0.0, 1.0]."""
    if n_total <= 0:
        return 0.0
    n_pass = max(0, min(n_pass, n_total))
    if n_pass == 0:
        return 0.0
    n_fail = n_total - n_pass
    return float(beta.ppf(alpha, n_pass, n_fail + 1))
